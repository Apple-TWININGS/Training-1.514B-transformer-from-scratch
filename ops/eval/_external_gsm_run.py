#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GSM8K official first-100 mini-set runner (greedy, 问/答 prompt).

Same prompt and numeric extraction as the project's earlier V15 GSM8K runner.
"""
from __future__ import annotations
import argparse, importlib.util, json, pathlib, re, sys
import torch
from tokenizers import Tokenizer
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("ev610", str(ROOT / "ops/eval/_eval610.py"))
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
ev.EVAL_DTYPE = "bf16"


def pred_of(a):
    m = re.findall(r"-?\d+(?:\.\d+)?", a.replace(",", ""))
    return float(m[-1]) if m else None


def gold_of(a):
    a = a.split("####")[-1].strip().replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", a)
    return float(m.group()) if m else None


def gen(model, tok, prompt, max_new=200):
    ids = tok.encode(prompt).ids
    out = list(ids)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    past = None
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x[:, -2048:]
        o = model(cur, past, use_cache=True)
        if isinstance(o, tuple):
            logits, past = (o[0], o[1]) if len(o) >= 2 else (o[0], None)
        else:
            logits, past = o, None
        nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt == ev.EOS:
            break
        out.append(nxt)
        x = torch.tensor([nxt], dtype=torch.long, device="cuda").view(1, 1)
    return tok.decode(out[len(ids):]).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data", default="docs/bench/external_small/gsm8k_100.jsonl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-new", type=int, default=200,
                    help="max new tokens per greedy generation (default 200 for historical comparability)")
    a = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / a.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    model = ev.build(a.ckpt)
    outdir = pathlib.Path(a.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{a.name}_gsm8k.jsonl"
    done = set(); ok = 0; mode = "w"
    if a.resume and out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l); done.add(int(o["id"])); ok += int(bool(o.get("ok")))
        mode = "a"
    with out.open(mode, encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            if int(r["id"]) in done:
                continue
            ans = gen(model, tok, "问：" + r["question"] + "\n答：", max_new=a.max_new)
            p, g = pred_of(ans), gold_of(r["answer"])
            good = p is not None and g is not None and abs(p - g) < 1e-6
            ok += int(good)
            f.write(json.dumps({"id": r["id"], "question": r["question"], "gold": g, "pred": p,
                                "ok": good, "raw": ans[:500]}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print("gsm8k", i, len(rows), "ok", ok, flush=True)
    print("DONE_GSM", a.name, ok, len(rows), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
