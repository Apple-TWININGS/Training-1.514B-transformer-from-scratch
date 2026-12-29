#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Collect V39 full-parameter expert results from 002 evaluation artifacts.

Reads the files written by ``ops/eval/_v39_fullparam_experts_queue.sh`` and
prints one compact section per arm.  Missing files are reported explicitly; this
script never turns a missing metric into zero.
"""
from __future__ import annotations

import argparse
import json
import pathlib


def read_json(p: pathlib.Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def read_jsonl(p: pathlib.Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.is_file() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="/root/autodl-tmp/eval/board")
    ap.add_argument("--ev", default="/root/autodl-tmp/eval/v39")
    ap.add_argument("--wmt", default="/root/autodl-tmp/eval/v39/wmt23_v39_mt_en_scores.json")
    a = ap.parse_args()
    board = pathlib.Path(a.board)
    ev = pathlib.Path(a.ev)

    for name in ("v39_mt_en", "v39_math_cot", "v39_tool_code"):
        print(f"===== {name} =====")
        p = board / f"{name}_610v3_score.json"
        s = read_json(p)
        if s:
            print(f"610-v3 total={s.get('total')}/{s.get('n')} rate={s.get('rate')}%")
            print("dims:", {k: f"{v['ok']}/{v['n']}" for k, v in s.get("dims", {}).items()})
        else:
            print(f"610-v3: MISSING {p}")

    wmt = read_json(pathlib.Path(a.wmt))
    print("===== WMT23 =====")
    if wmt:
        for k, v in wmt.items():
            print(k, "n", v.get("n"), "COMET", v.get("comet_mean"))
            for d, dv in v.get("by_direction", {}).items():
                print(" ", d, dv)
    else:
        print(f"WMT scores: MISSING {a.wmt}")

    print("===== math eval =====")
    gsm = read_jsonl(ev / "v39_math_cot_gsm8k.jsonl")
    if gsm is not None:
        print("GSM8K-100", sum(int(bool(r.get("ok"))) for r in gsm), "/", len(gsm))
    else:
        print("GSM8K-100: MISSING")
    for tag, fn in (("arith", "v39_math_cot_arith_holdout.json"),
                    ("math_extra", "v39_math_cot_math_extra_holdout.json")):
        s = read_json(ev / fn)
        if s:
            print(tag, f"{s.get('ok')}/{s.get('n')}", "by_kind", s.get("by_kind"))
        else:
            print(f"{tag}: MISSING {ev / fn}")

    print("===== BFCL =====")
    rows = read_jsonl(ev / "v39_tool_code_bfcl400.jsonl")
    if rows is not None:
        ok = sum(1 for r in rows if r.get("ok"))
        print(f"BFCL-400 {ok}/{len(rows)} = {100*ok/max(1,len(rows)):.2f}%")
    else:
        print("BFCL-400: MISSING")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
