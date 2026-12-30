#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fast creative-dimension-only run of 610-v3en (30 items) for story iterations.

Uses the same prompt format and greedy decoding as _board610_run.py; output can
be scored by _board610_score.py --bench-version v3en.  This is for iteration
screening only; final arms still get the full 610 board.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
import time

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def load_bench(version: str = "v3en") -> dict:
    spec = importlib.util.spec_from_file_location("bscore", REPO / "ops/eval/_board610_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.load_bench(REPO, version)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench-version", default="v3en")
    ap.add_argument("--dim", default="creative")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    tok = __import__("tokenizers").Tokenizer.from_file(ev.TOK)
    model = ev.build(a.ckpt)
    bench = load_bench(a.bench_version)
    items = [(suite, it) for (suite, _qid), it in bench.items() if it.get("dim") == a.dim]
    items.sort(key=lambda x: (x[0], int(x[1].get("id", 0))))
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w", encoding="utf-8") as f:
        for i, (suite, it) in enumerate(items, 1):
            ans = ev.gen(model, tok, f"问：{it['q']}\n答：", max_new=int(it.get("max_tok") or 96))
            f.write(json.dumps({"suite": suite, "qid": int(it["id"]),
                                "dim": it.get("dim"), "q": it["q"], "text": ans},
                               ensure_ascii=False) + "\n")
            if i % 10 == 0:
                print(f"  {i}/{len(items)} {time.time()-t0:.0f}s", flush=True)
    print(json.dumps({"ckpt": a.ckpt, "rows": len(items), "out": str(out),
                      "secs": round(time.time() - t0, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
