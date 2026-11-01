#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""给任意题库算分（不依赖 `_bench_report.py` 的旧口径）。

为什么单独写
------------
`ops/_bench_report.py` 在 `bench300-v3` 上直接抛异常（它按旧卷字段做了假设），
但跑分产物（jsonl）是齐的。这里只做一件事：按 `dim` 分列算通过率 + 两种总分。

用法
----
    python ops/eval/_score_runs.py --bench docs/bench/bench300-v3.json \
        --runs /root/autodl-tmp/v3_runs/*.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, "/root/repo" if pathlib.Path("/root/repo").is_dir() else ".")
from research.bench_judge import judge_item  # noqa: E402



def _normalize(ck: dict) -> dict:
    """把 any=[[同义组],…] 迁到 all，保证判据器能跑（它要求 any 是 list[str]）。"""
    if not isinstance(ck, dict):
        return ck
    out, groups = {}, []
    any_ = ck.get("any")
    if isinstance(any_, list):
        flat = []
        for g in any_:
            if isinstance(g, list):
                groups.append([str(x) for x in g])
            else:
                flat.append(str(g))
        if flat:
            out["any"] = flat
    for key in ("all", "all2"):
        for g in ck.get(key) or []:
            groups.append([str(x) for x in g] if isinstance(g, list) else [str(g)])
    if groups:
        seen, uniq = set(), []
        for g in groups:
            k = tuple(sorted(g))
            if k not in seen:
                seen.add(k)
                uniq.append(g)
        out["all"] = uniq
    for k in ("num", "regex", "not", "json", "json_any_seq", "reqs",
              "len_min", "len_max", "lines_min", "points_min", "not_name"):
        if k in ck:
            out[k] = ck[k]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()

    items = json.loads(pathlib.Path(args.bench).read_text(encoding="utf-8"))
    by_id = {it["id"]: it for it in items}
    dims = sorted({it["dim"] for it in items})
    print(f"题库 {len(items)} 题 · 维度 {dims}\n")
    head = f"{'模型':<16}{'逐题':>7}{'维度等权':>9}  " + " ".join(f"{d[:6]:>8}" for d in dims)
    print(head)
    print("-" * len(head))

    for path in sorted(args.runs):
        p = pathlib.Path(path)
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok_by_dim: dict[str, list[int]] = {d: [0, 0] for d in dims}
        tot = [0, 0]
        for r in rows:
            it = by_id.get(r.get("qid") or r.get("id"))
            if not it:
                continue
            ans = str(r.get("text") or r.get("answer") or "")
            ok = bool(judge_item({**it, "check": _normalize(it.get("check") or {})}, ans, "eos").get("ok"))
            tot[0] += ok
            tot[1] += 1
            d = it["dim"]
            ok_by_dim[d][0] += ok
            ok_by_dim[d][1] += 1
        rates = []
        for d in dims:
            a, b = ok_by_dim[d]
            if b:
                rates.append(a / b)
        per_item = tot[0] / max(tot[1], 1)
        dim_eq = sum(rates) / max(len(rates), 1)
        cells = " ".join(f"{ok_by_dim[d][0]}/{ok_by_dim[d][1]:<5}" for d in dims)
        print(f"{p.stem:<16}{per_item:>7.1%}{dim_eq:>9.1%}  {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
