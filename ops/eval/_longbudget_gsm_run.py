#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GSM8K-100 long-budget / sampling experiment.

Same prompt ("问：{q}\\n答："), same model builder (bf16) and same last-number
answer extraction as ops/eval/_external_gsm_run.py (the 200-token greedy
baseline).  Adds configurable max_new, temperature/top-p/top-k sampling,
multiple samples, EOS/truncation statistics and pass@k.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import re
import sys
import time

import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("ev610", str(ROOT / "ops/eval/_eval610.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
ev.EVAL_DTYPE = os.environ.get("EVAL_DTYPE", "bf16")


def pred_of(a: str):
    m = re.findall(r"-?\d+(?:\.\d+)?", str(a).replace(",", ""))
    return float(m[-1]) if m else None


def gold_of(a: str):
    a = a.split("####")[-1].strip().replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", a)
    return float(m.group()) if m else None


@torch.inference_mode()
def gen(model, tok, prompt: str, max_new: int, temperature: float = 0.0,
        top_p: float = 1.0, top_k: int = 0, presence_penalty: float = 0.0):
    ids = tok.encode(prompt).ids
    out = list(ids)
    dev = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    past = None
    seen = set()
    finish = "length"
    max_seq = int(getattr(model, "max_seq", 4096))
    max_new = min(int(max_new), max(1, max_seq - len(ids)))
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x[:, -2048:]
        o = model(cur, past, use_cache=True)
        if isinstance(o, tuple) and len(o) == 2 and o[1] is not None:
            logits, past = o
        else:
            logits, past = (o[0] if isinstance(o, tuple) else o), None
        nt = logits[0, -1].float().clone()
        if presence_penalty and seen:
            for tid in seen:
                nt[tid] -= presence_penalty
        if temperature <= 0:
            nxt = int(nt.argmax())
        else:
            nt = nt / temperature
            if top_k and top_k > 0:
                k = min(int(top_k), nt.numel())
                vals, _ = torch.topk(nt, k)
                cutoff = vals[-1]
                nt[nt < cutoff] = -float("inf")
            if top_p and top_p < 1.0:
                sl, si = torch.sort(nt, descending=True)
                probs = torch.softmax(sl, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                remove = cum > top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                nt[si[remove]] = -float("inf")
            probs = torch.softmax(nt, dim=-1)
            nxt = int(torch.multinomial(probs, 1).item())
        if nxt == ev.EOS:
            finish = "eos"
            break
        out.append(nxt)
        seen.add(nxt)
        x = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(out[len(ids):]).strip(), len(out) - len(ids), finish


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default="docs/bench/external_small/gsm8k_100.jsonl")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--limit", type=int, default=100)
    a = ap.parse_args()

    rows = [json.loads(l) for l in (ROOT / a.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    tok = Tokenizer.from_file(getattr(ev, "TOK"))
    model = ev.build(a.ckpt)
    outdir = pathlib.Path(a.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    outpath = outdir / f"{a.name}_{a.tag}.jsonl"
    records = []
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        prompt = "问：" + r["question"] + "\n答："
        gold = gold_of(r["answer"])
        for s in range(a.samples):
            torch.manual_seed(a.seed + i * 1000 + s)
            ans, n_new, finish = gen(model, tok, prompt, a.max_new,
                                     a.temperature, a.top_p, a.top_k, a.presence_penalty)
            pred = pred_of(ans)
            ok = pred is not None and gold is not None and abs(pred - gold) < 1e-6
            records.append({"id": r["id"], "sample": s, "question": r["question"],
                            "gold": gold, "pred": pred, "ok": bool(ok), "raw": ans,
                            "n_new": n_new, "finish": finish,
                            "max_new": a.max_new, "temperature": a.temperature,
                            "top_p": a.top_p, "top_k": a.top_k,
                            "presence_penalty": a.presence_penalty})
        if i % 10 == 0:
            okn = sum(1 for x in records if x["ok"])
            print(f"{a.name} {a.tag} {i}/{len(rows)} ok={okn}/{len(records)} "
                  f"secs={time.time()-t0:.0f}", flush=True)
    with outpath.open("w", encoding="utf-8") as f:
        for x in records:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # pass@k = fraction of questions with at least one correct sample.
    byq = {}
    for x in records:
        byq.setdefault(int(x["id"]), []).append(bool(x["ok"]))
    pass_k = sum(1 for v in byq.values() if any(v)) / max(1, len(byq))
    summary = {
        "name": a.name, "tag": a.tag, "n_items": len(rows), "samples": a.samples,
        "max_new": a.max_new, "temperature": a.temperature, "top_p": a.top_p,
        "top_k": a.top_k, "presence_penalty": a.presence_penalty,
        "n_generations": len(records),
        "per_sample_ok": sum(1 for x in records if x["ok"]),
        "per_sample_accuracy": sum(1 for x in records if x["ok"]) / max(1, len(records)),
        "pass_at_k": pass_k,
        "avg_n_new": sum(x["n_new"] for x in records) / max(1, len(records)),
        "max_n_new": max((x["n_new"] for x in records), default=0),
        "eos_rate": sum(1 for x in records if x["finish"] == "eos") / max(1, len(records)),
        "trunc_rate": sum(1 for x in records if x["finish"] == "length") / max(1, len(records)),
        "secs": round(time.time() - t0, 1),
    }
    (outdir / f"{a.name}_{a.tag}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
