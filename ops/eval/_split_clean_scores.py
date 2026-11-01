#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""把 300 题分成「干净 219」与「训练过的 81」，分别算分（用户 2026-10-31 提醒）。

背景
----
`docs/bench/mistake_registry.json` 里记着：L3 那轮把 **81 个题号**送进了训练集。
之后老 Agent 的做法是：300 题照跑，但**算分时把 81 题排除**（剩下 219 题才是干净口径）。

我们之前一直按 300 算（分母 88/47/49/14/14/18/30/25/15 = 300），所以**分数被抬高了**。
本脚本对已有跑分产物重新算两套分：

    all300   全部 300
    clean219 排除 trained_qids 之后

用法
----
    python ops/eval/_split_clean_scores.py --runs /root/autodl-tmp/bench_runs/s16_arm*.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, "/root/repo" if pathlib.Path("/root/repo").is_dir() else ".")
from research.bench_judge import judge_item  # noqa: E402

BENCH = pathlib.Path("docs/bench/bench200.json")
REG = pathlib.Path("docs/bench/mistake_registry.json")
DIMS = ["knowledge", "reasoning", "safety", "agent", "halluc", "eq", "creative", "code", "fmt"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()

    bench = {q["id"]: q for q in json.loads(BENCH.read_text(encoding="utf-8"))}
    trained = set(json.loads(REG.read_text(encoding="utf-8")).get("trained_qids") or [])
    print(f"题库 {len(bench)} 题 · 训练过的 {len(trained)} 题 → 干净 {len(bench) - len(trained)} 题")
    print(f"{'模型':<16}{'all300':>8}{'clean219':>10}{'Δ':>7}   {'逐维(clean219)'}")

    for path in args.runs:
        p = pathlib.Path(path)
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        dim_ok = {d: [0, 0] for d in DIMS}
        tot = [0, 0]
        tot_all = [0, 0]
        for r in rows:
            qid = r.get("qid") or r.get("id")
            q = bench.get(qid)
            if not q:
                continue
            ans = str(r.get("text") or r.get("answer") or "")
            v = judge_item(q, ans, "eos")
            ok = bool(v.get("ok"))
            dim = q["dim"]
            tot_all[0] += ok
            tot_all[1] += 1
            if qid in trained:
                continue
            tot[0] += ok
            tot[1] += 1
            if dim in dim_ok:
                dim_ok[dim][0] += ok
                dim_ok[dim][1] += 1
        a = tot_all[0] / max(tot_all[1], 1)
        c = tot[0] / max(tot[1], 1)
        detail = " ".join(f"{d[:4]}:{dim_ok[d][0]}/{dim_ok[d][1]}" for d in DIMS if dim_ok[d][1])
        print(f"{p.stem:<16}{a:>8.1%}{c:>10.1%}{c - a:>+7.1%}   {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
