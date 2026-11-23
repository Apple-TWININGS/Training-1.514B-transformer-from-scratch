#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""复算 deepseek-flash 在 610 上的分数（2026-11-17）

背景：风控中台的 agent 用我们的 `judge_item` 跑了一遍 610，报 403/610 = 66.1%，
但 code 维只有 7/25，失败理由 17 条是「代码里混中文（不是有效代码）」——
抽样看答案是对的（例如 ```python def rev(s): return s[::-1] ``` 后面跟中文示例）。

**根因**：旧 code 判据把「代码块外带中文解释」误判成「代码里混中文」。
本脚本用新判据（抽代码块 → ast.parse）重判它存下来的原始答案。

用法：
  python ops/eval/_rejudge_flash.py \
      --raw "D:/My Works/oss_compliance_hub/data/eval_api_610.raw.jsonl" \
      --tool D:/from-laptop/_flash_tool_bench.json \
      --supp D:/from-laptop/_flash_supp_bench.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from research.bench_judge import judge_item  # noqa: E402


def load_items(paths: list[pathlib.Path]) -> dict[int, dict]:
    items: dict[int, dict] = {}
    for p in paths:
        if not p.is_file():
            print(f"  ⚠️ 跳过（不存在）: {p}")
            continue
        for it in json.loads(p.read_text(encoding="utf-8")):
            items[it["id"]] = it
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=r"D:/My Works/oss_compliance_hub/data/eval_api_610.raw.jsonl")
    ap.add_argument("--tool", default="D:/from-laptop/_flash_tool_bench.json")
    ap.add_argument("--supp", default="D:/from-laptop/_flash_supp_bench.json")
    ap.add_argument("--v3", default=str(REPO / "docs/bench/bench300-v3.json"))
    a = ap.parse_args()

    items = load_items([pathlib.Path(a.v3), pathlib.Path(a.tool), pathlib.Path(a.supp)])
    print(f"bench 题 {len(items)}")
    rows = [json.loads(x) for x in pathlib.Path(a.raw).open(encoding="utf-8") if x.strip()]
    print(f"原始答案 {len(rows)}")

    dims: dict[str, list[int]] = {}
    total = n = 0
    for r in rows:
        qid = r.get("qid") or r.get("id")
        it = items.get(qid)
        if not it:
            continue
        txt = r.get("answer") or r.get("text") or ""
        ok = bool(judge_item(it, txt).get("ok"))
        n += 1
        total += ok
        d = it.get("dim") or "?"
        dims.setdefault(d, [0, 0])
        dims[d][0] += ok
        dims[d][1] += 1

    print(f"\n新判据：{total}/{n} = {total / max(1, n) * 100:.1f}%")
    for d, (ok, t) in sorted(dims.items(), key=lambda kv: -kv[1][1]):
        print(f"  {d:<12}{ok:>3}/{t:<4}{ok / t * 100:>6.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
