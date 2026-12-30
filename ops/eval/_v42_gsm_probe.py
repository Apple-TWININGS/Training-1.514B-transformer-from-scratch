#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Probe V42 SFT on GSM8K-train prompts with G samples, for GRPO selection.

Saturation after SFT is the main risk: if all G samples are correct (or all
wrong) GRPO has zero advantage and wastes a step.  This script samples a prefix
of the shuffled train pool, records pass@G, and writes the mixed prompts for a
short GRPO pilot.  It does not modify the policy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import sys
import time

import torch


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=512, help="number of prompts to probe")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parents[2]
    os.environ["EVAL_DTYPE"] = os.environ.get("EVAL_DTYPE", "bf16")
    ev = _load("ev610", root / "ops/eval/_eval610.py")
    ev.EVAL_DTYPE = "bf16"
    grpo = _load("grpo", root / "ops/train/_grpo.py")
    rw = _load("rl_reward_gsm", root / "ops/train/_rl_reward_gsm.py")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.tok)
    model = ev.build(a.init).to(a.device).eval()
    pool = [json.loads(l) for l in open(a.pool, encoding="utf-8") if l.strip()]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(int(json.loads(l)["id"]))
    rows = pool[a.start:a.start + a.n]
    t0 = time.time()
    n_done = 0
    counts = {"all_correct": 0, "all_wrong": 0, "mixed": 0}
    with out.open("a", encoding="utf-8") as f:
        for k, item in enumerate(rows, 1):
            if int(item["id"]) in done:
                continue
            prompt = "问：" + item["q"] + "\n答："
            gen = grpo.sample_group(model, tok, prompt, a.group, a.max_new,
                                    a.temp, a.top_p, a.device)
            texts = [t for t, _ in gen]
            scs = [rw.score_answer(item, t) for t in texts]
            n_ok = sum(1 for s in scs if s["ok"])
            n_fmt = sum(1 for s in scs if s.get("format_ok"))
            rec = {"id": item["id"], "q": item["q"], "a": item["a"], "gold": item["gold"],
                   "n": a.group, "n_ok": n_ok, "pass_rate": n_ok / a.group,
                   "n_format": n_fmt, "reward_mean": round(sum(s["reward"] for s in scs) / a.group, 4),
                   "max_new": a.max_new, "temp": a.temp}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_done += 1
            bucket = "all_correct" if n_ok == a.group else ("all_wrong" if n_ok == 0 else "mixed")
            counts[bucket] += 1
            if k % 10 == 0:
                el = time.time() - t0
                print(f"probe {k}/{len(rows)} · done {n_done} · {el/max(n_done,1):.1f}s/prompt · "
                      f"mixed {counts['mixed']} all_ok {counts['all_correct']} all_wrong {counts['all_wrong']}",
                      flush=True)
    # Recompute buckets from the full probed prefix, including resumed rows.
    recs = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if int(r["id"]) in {int(x["id"]) for x in rows}]
    buckets = {"all_correct": 0, "all_wrong": 0, "mixed": 0}
    for r in recs:
        n_ok = int(r["n_ok"])
        if n_ok == int(r["n"]):
            buckets["all_correct"] += 1
        elif n_ok == 0:
            buckets["all_wrong"] += 1
        else:
            buckets["mixed"] += 1
    mixed = [r for r in recs if 0 < int(r["n_ok"]) < int(r["n"])]
    mixed_path = out.with_name(out.stem + "_mixed.jsonl")
    mixed_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mixed) + "\n",
                          encoding="utf-8")
    st = {"init": a.init, "pool": a.pool, "probed": len(recs), "start": a.start,
          "n_requested": a.n, "group": a.group, "max_new": a.max_new,
          "temp": a.temp, "buckets": buckets, "mixed_out": str(mixed_path),
          "elapsed_s": round(time.time() - t0, 1)}
    out.with_name(out.stem + "_summary.json").write_text(
        json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(st, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
