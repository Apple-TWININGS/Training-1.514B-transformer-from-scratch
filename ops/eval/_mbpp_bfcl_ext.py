#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V11 HardBench external evals on 051: MBPP sanitized (427) + BFCL v3 simple (400).

Protocol
--------
* model : /root/autodl-tmp/ckpt_sft_233000_v11_hardbench.pt via the unmodified
          /root/repo/ops/eval/_eval610.py build()
* decode: greedy argmax, no sampling / no repetition penalty, stop at EOS (id 1);
          identical token loop to /root/autodl-tmp/pilot/_eval_arm_v14.py
* MBPP  : sanitized-mbpp.json, all 427; prompt-only zero-shot (question text is
          NOT augmented with function name / tests); execute code + official
          test_imports + official assert list in a subprocess (timeout 10s).
* BFCL  : BFCL_v3_simple.json, all 400 (simple_0..simple_399) with the official
          possible_answer/BFCL_v3_simple.json; V11's 要求/问/答 tool prompt asks
          for {"tool": "<function>", "args": {...}}; scoring is the ported
          official simple_function_checker (Python AST/value normalization).

Usage (remote, /root/miniconda3/bin/python):
  python _mbpp_bfcl_ext.py --task mbpp --out <jsonl> [--max-new 320]
  python _mbpp_bfcl_ext.py --task bfcl --out <jsonl> [--variant plain|oneshot]
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from tokenizers import Tokenizer  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import _mbpp_bfcl_scoring as S  # noqa: E402

EV610 = "/root/repo/ops/eval/_eval610.py"
TOK_PATH = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
CKPT = "/root/autodl-tmp/ckpt_sft_233000_v11_hardbench.pt"
DATA_DIR = "/root/autodl-tmp/external_mbpp_bfcl/data"
EOS = 1


def load_ev():
    spec = importlib.util.spec_from_file_location("ev610", EV610)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


@torch.no_grad()
def gen(model, tok, prompt: str, max_new: int):
    """Verbatim greedy loop of _eval_arm_v14.py; returns (text, token_ids)."""
    ids = tok.encode(prompt).ids[-2048:]
    out = list(ids)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    past = None
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x
        o = model(cur, past, use_cache=True)
        if isinstance(o, tuple):
            logits, past = (o[0], o[1]) if len(o) >= 2 else (o[0], None)
        else:
            logits, past = o, None
        nxt = int(torch.argmax(logits[0, -1]).item())
        out.append(nxt)
        if nxt == EOS:
            break
        x = torch.tensor([nxt], dtype=torch.long, device="cuda").view(1, 1)
    del past
    gc.collect()
    torch.cuda.empty_cache()
    gen_ids = out[len(ids):]
    return tok.decode(gen_ids, skip_special_tokens=True).strip(), gen_ids


def load_done(path):
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8", errors="replace"):
            if line.strip():
                try:
                    r = json.loads(line)
                    done[r["key"]] = r
                except Exception:  # noqa: BLE001  (tolerate a half-written last line)
                    continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["mbpp", "bfcl"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--max-new", type=int, default=0)
    ap.add_argument("--variant", default="plain", choices=["plain", "oneshot"])
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--shard", default="0/1", help="i/N: process only items whose index %% N == i")
    ap.add_argument("--skip-file", default="", help="comma-separated extra jsonl files whose keys count as done")
    a = ap.parse_args()

    ev = load_ev()
    os.environ["EVAL_DTYPE"] = "" if a.dtype == "fp32" else a.dtype
    tok = Tokenizer.from_file(TOK_PATH)
    t_load = time.time()
    model = ev.build(a.ckpt)
    torch.cuda.synchronize()
    print(f"[load] {time.time() - t_load:.1f}s ckpt={a.ckpt} dtype={a.dtype}", flush=True)

    max_new = a.max_new or (320 if a.task == "mbpp" else 160)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = load_done(a.out)
    already = dict(done)
    if a.skip_file:
        for p in a.skip_file.split(","):
            if p.strip():
                already.update(load_done(p.strip()))
    print(f"[{a.task}] resume: already_done={len(done)} skip_extra={len(already) - len(done)} "
          f"variant={a.variant} max_new={max_new} shard={a.shard}", flush=True)

    if a.task == "mbpp":
        items = json.load(open(os.path.join(a.data_dir, "sanitized-mbpp.json"), encoding="utf-8"))
    else:
        items = [json.loads(l) for l in open(
            os.path.join(a.data_dir, "BFCL_v3_simple.json"), encoding="utf-8") if l.strip()]
        gts = {json.loads(l)["id"]: json.loads(l) for l in open(
            os.path.join(a.data_dir, "possible_answer_BFCL_v3_simple.json"),
            encoding="utf-8") if l.strip()}
        assert len(items) == 400 and len(gts) == 400

    if a.ids:
        wanted = set(a.ids.split(","))
        items = [x for x in items if (str(x["task_id"]) if a.task == "mbpp" else x["id"]) in wanted]
    if a.limit:
        items = items[: a.limit]
    shard_i, shard_n = (int(x) for x in a.shard.split("/"))
    indexed = [x for j, x in enumerate(items) if j % shard_n == shard_i]

    t0 = time.time()
    n_new = 0
    total_tok = 0
    with open(a.out, "a", encoding="utf-8") as f:
        for i, it in enumerate(indexed, 1):
            key = str(it["task_id"]) if a.task == "mbpp" else it["id"]
            if key in already:
                continue
            if a.task == "mbpp":
                prompt = S.MBPP_TEMPLATE.format(prompt=it["prompt"])
            else:
                prompt = S.build_bfcl_prompt(it, a.variant)
            plen = len(tok.encode(prompt).ids)
            t1 = time.time()
            raw, gen_ids = gen(model, tok, prompt, max_new)
            gen_sec = time.time() - t1
            rec = {"key": key, "prompt": prompt, "prompt_len": plen, "raw": raw,
                   "n_tok": len(gen_ids),
                   "hit_eos": bool(gen_ids and gen_ids[-1] == EOS),
                   "gen_sec": round(gen_sec, 3)}
            if a.task == "mbpp":
                code = S.extract_code(raw)
                res = S.run_mbpp_case(code, it["test_imports"], it["test_list"], timeout=a.timeout)
                rec.update({"task_id": it["task_id"], "bench_prompt": it["prompt"],
                            "code": code, "passed": res["passed"],
                            "ok": res["passed"], "error_type": res["error_type"],
                            "stderr_tail": res["stderr_tail"], "exec_sec": res["sec"],
                            "test_imports": it["test_imports"],
                            "test_list": it["test_list"]})
            else:
                sc = S.score_bfcl_item(it, gts[it["id"]], raw)
                rec.update(sc)
                rec["bench_prompt"] = it["question"][0][0]["content"]
                rec["gold"] = gts[it["id"]]["ground_truth"]
            done[key] = rec
            n_new += 1
            total_tok += len(gen_ids)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n_new % a.log_every == 0 or i == len(indexed):
                ok = sum(1 for r in done.values() if r.get("ok"))
                print(f"[{a.task}] shard={a.shard} new={n_new}/{len(indexed)} done_file={len(done)} "
                      f"ok={ok} tok={total_tok} tok/s={total_tok / max(1e-9, time.time() - t0):.1f} "
                      f"last={gen_sec:.2f}s mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB "
                      f"elapsed={time.time() - t0:.0f}s", flush=True)
            if n_new == 5 and i < len(indexed):
                print("SAMPLE_RAW", key, "=>", raw.replace("\n", "\\n")[:400], flush=True)

    ok = sum(1 for r in done.values() if r.get("ok"))
    n = len(done)
    print(f"DONE_{a.task.upper()} shard={a.shard} ok={ok} n={n} rate={ok / max(1, n):.4f} "
          f"elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
