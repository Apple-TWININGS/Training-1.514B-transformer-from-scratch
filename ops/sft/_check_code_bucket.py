#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""查 `sft_code` 的答案形状，看它和 bench 判据对不对得上。

背景（2026-10-31）
------------------
跑分结果：`code` 只有 2/25。判据是**关键词 + 净化闸**：
    check 例：{'all': [['%'], ['for','range','while']]} · {'any': ['[::-1]','reversed']}
    净化闸：代码里**不许有中文**、括号要配对、函数名合法
所以「答案里有没有这些关键词」「代码里有没有中文」直接决定分数。
"""
from __future__ import annotations

import json
import pathlib
import re

P = pathlib.Path("docs/sft/buckets_final/sft_code.jsonl")
CJK = re.compile(r"[\u4e00-\u9fff]")
KW = ["%", "for", "range", "while", "max", "count", "[::-1]", "reversed", "temp", "return"]
FENCE = "`" * 3


def main() -> int:
    rows = [json.loads(l) for l in P.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(rows)
    n_kw = sum(1 for r in rows if any(k in r["answer"] for k in KW))
    n_cjk = sum(1 for r in rows if CJK.search(r["answer"]))
    n_fence = sum(1 for r in rows if FENCE in r["answer"])
    n_def = sum(1 for r in rows if re.search(r"\bdef\b|\bclass\b|\bfunc\b", r["answer"]))
    print(f"sft_code {n} 条")
    print(f"  含判据关键词 {n_kw} ({n_kw / n:.0%})")
    print(f"  含中文        {n_cjk} ({n_cjk / n:.0%})   ← 净化闸会因中文判失败")
    print(f"  有代码块围栏  {n_fence} ({n_fence / n:.0%})")
    print(f"  有 def/class  {n_def} ({n_def / n:.0%})")
    print("\n抽样 3 条：")
    for r in rows[:3]:
        print("--- Q:", r["prompt"][:70].replace("\n", " "))
        print("    A:", r["answer"][:200].replace("\n", " "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
