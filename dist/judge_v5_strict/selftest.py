#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""judge_v5_strict 自检：重算 S16 / S16+50M CPT 的 610-v1 分数，并断言关键修复点生效。

用法：python dist/judge_v5_strict/selftest.py
期望：S16 = 82，dense = 131（原版 judge_v5 为 104 / 151）。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from judge import judge_item  # noqa: E402


def load_bench():
    out = {}
    for suite, p, skip in [("v3", "docs/bench/bench300-v3-1123.json", True),
                           ("tool", "dist/20261122/bench/tool_125.json", False),
                           ("supp", "dist/20261122/bench/supp_200.json", False)]:
        items = json.loads((REPO / p).read_text(encoding="utf-8"))
        if isinstance(items, dict):
            items = items.get("items") or items.get("questions") or []
        for it in items:
            if skip and it.get("dim") == "agent":
                continue
            out[(suite, str(it.get("id")))] = it
    return out


def main() -> int:
    bench = load_bench()
    rows = json.loads((REPO / "docs/bench/board610-20261231/merged.json").read_text(encoding="utf-8"))
    assert len(bench) == 610 and len(rows) == 610

    scores = {}
    dims = {}
    for key in ("s16", "den"):
        ok = 0
        dc = collections.Counter()
        for r in rows:
            bi = bench[(r["suite"], str(r["id"]))]
            v = judge_item(bi, r[key])
            if v.get("ok"):
                ok += 1
                dc[r["dim"]] += 1
        scores[key] = ok
        dims[key] = dict(dc)
    print(f"S16={scores['s16']} dense={scores['den']} delta={scores['den']-scores['s16']:+d}")
    print("dims:", {d: (dims["s16"].get(d, 0), dims["den"].get(d, 0)) for d in dims["den"]})
    assert scores == {"s16": 82, "den": 131}, scores
    exp = {"knowledge": (19, 33), "agent": (10, 16), "domain": (12, 32), "reasoning": (8, 10),
           "safety": (9, 9), "english": (2, 3), "translation": (0, 0), "creative": (7, 7),
           "fmt": (5, 4), "eq": (9, 15), "halluc": (0, 1), "code": (1, 1)}
    for d, (a, b) in exp.items():
        got = (dims["s16"].get(d, 0), dims["den"].get(d, 0))
        assert got == (a, b), (d, got, (a, b))

    # --- 关键修复点断言 ---
    by = {(r["suite"], str(r["id"])): r for r in rows}
    epc = next(r for r in rows if "EPC" in r["q"])
    bi = bench[(epc["suite"], str(epc["id"]))]
    r_epc = by[(epc["suite"], str(epc["id"]))]
    v_s16 = judge_item(bi, r_epc["s16"])
    v_den = judge_item(bi, r_epc["den"])
    print("EPC S16:", v_s16, "| dense:", v_den)
    assert v_s16["ok"] is False, "短答案宽容应已关闭：EPC 的 '设计、设计、咨询。' 必须判错"
    assert v_den["ok"] is False

    # 子序列：analysis 复数题，dense 答 "is 'analysis' ..." 原版判对，strict 必须判错
    q = next(r for r in rows if "plural form of 'analysis'" in r["q"])
    bi = bench[(q["suite"], str(q["id"]))]
    print("analysis-plural dense:", judge_item(bi, q["den"]))
    assert judge_item(bi, q["den"])["ok"] is False, "长词子序列应已关闭"
    # 1024 题
    q = next(r for r in rows if "2 to the power of 10" in r["q"])
    bi = bench[(q["suite"], str(q["id"]))]
    print("2^10 dense:", judge_item(bi, q["den"]))
    assert judge_item(bi, q["den"])["ok"] is False, "长词子序列应已关闭"
    # 推理取 want 最后一个数字：60 页题（want 12），dense "60 - 6 = 48 页。" 原版判对
    q = next(r for r in rows if "一本书共 60 页" in r["q"])
    bi = bench[(q["suite"], str(q["id"]))]
    print("60-page dense:", judge_item(bi, q["den"]))
    assert judge_item(bi, q["den"])["ok"] is False, "推理数字应改取 want 最后一个"
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
