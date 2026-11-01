#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""故障排查问答：精确去重 + 质量闸 + 定稿到 1500 条。

为什么还要一遍
--------------
生成时 8 线程并发，模型会重复吐同一批硬件/报错组合（尤其 `batch JSON 解析失败`
重试那几批），文件里已有 1500+ 但可能重复。这里：
  1. **精确去重**：题面归一化（去空白/标点）后取 blake2b；
  2. **近重复去重**：题面前 30 字相同即视为重复；
  3. **质量闸**：必须含【问题】【回答】、`1. 原因分析`、`2. 修复步骤`，答案 ≥120 字，
     且 `2. 修复步骤` 下 ≥2 条编号步骤；
  4. 定稿裁到 1500 条，输出 `tech_debug_1500.jsonl` + 统计。

用法
----
    python ops/sft/_finalize_tech_debug.py --want 1500
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re

SRC = pathlib.Path("docs/sft/tech_debug.jsonl")
OUT = pathlib.Path("docs/sft/tech_debug_1500.jsonl")
REPORT = pathlib.Path("docs/sft/tech_debug_stats.md")


def norm(s: str) -> str:
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[，。；：、（）()【】\[\]“”\"'!！?？,.:;~`\-—…]", "", s)
    return s.lower()


def valid(r: dict) -> tuple[bool, str]:
    p, a = r.get("prompt", ""), r.get("answer", "")
    if "【问题】" not in p:
        return False, "缺【问题】"
    if "【回答】" not in a or "1. 原因分析" not in a or "2. 修复步骤" not in a:
        return False, "缺三段结构"
    if len(a) < 120:
        return False, "答案太短"
    steps = re.findall(r"^\s+\d+\)", a, re.M)
    if len(steps) < 2:
        return False, "步骤不足 2 条"
    return True, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=1500)
    args = ap.parse_args()

    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"原始 {len(rows)} 条")

    seen_hash: set[str] = set()
    seen_head: set[str] = set()
    kept, drop_reason = [], {}
    for r in rows:
        ok, why = valid(r)
        if not ok:
            drop_reason[why] = drop_reason.get(why, 0) + 1
            continue
        h = hashlib.blake2b(norm(r["prompt"]).encode(), digest_size=8).hexdigest()
        if h in seen_hash:
            drop_reason["题面完全重复"] = drop_reason.get("题面完全重复", 0) + 1
            continue
        head = norm(r["prompt"])[:30]
        if head in seen_head:
            drop_reason["题面开头重复"] = drop_reason.get("题面开头重复", 0) + 1
            continue
        seen_hash.add(h)
        seen_head.add(head)
        kept.append(r)

    print(f"去重+质检后 {len(kept)} 条；丢弃原因 {drop_reason}")
    if len(kept) < args.want:
        print(f"⚠️ 不够 {args.want}，实际 {len(kept)}——再跑一次生成器补齐即可")

    final = kept[:args.want]
    with open(OUT, "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    L = [len(r["answer"]) for r in final]
    topics: dict[str, int] = {}
    for r in final:
        t = (r.get("_meta") or {}).get("topic", "?")
        topics[t] = topics.get(t, 0) + 1
    REPORT.write_text("\n".join([
        "# 故障排查问答定稿（2026-10-30）", "",
        f"* 原始 {len(rows)} 条 → 去重质检后 {len(kept)} → **定稿 {len(final)} 条**",
        f"* 丢弃原因：{drop_reason}",
        f"* 答案长度 min {min(L)} · 中位 {sorted(L)[len(L)//2]} · max {max(L)} 字",
        "", "## 按领域分布", "", "| 领域 | 条数 |", "|---|---|",
        *[f"| {k} | {v} |" for k, v in sorted(topics.items(), key=lambda kv: -kv[1])],
    ]), encoding="utf-8")
    print(f"→ {OUT}（{len(final)} 条）· 报告 {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
