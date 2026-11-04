"""查现有 SFT 数据里是否已含这批小说，以及它们是以什么形态存在的。

要回答两个问题
--------------
1. 小说内容在不在 final6 / pair_v8 里？
2. 如果在，为什么模型还是不会写长文？
   （可能原因：被切成很短、被当"问答"而非"创作"、或占比极小）
"""
from __future__ import annotations

import json
import pathlib
import re

FINAL6 = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\sft\buckets_final6")

#: 从小说里抽的签名串（人物名 + 独特短语）
SIGS = ["陈深", "陈远之", "拉尼亚凯亚", "异步收敛", "第四维风险对冲", "牛马",
        "平行宇宙", "霸总考研", "异乎", "老姚"]

print(f"扫描 {FINAL6}（{len(list(FINAL6.glob('*.jsonl')))} 个桶）\n")

hits = {}
tag_hits = {}
for f in sorted(FINAL6.glob("*.jsonl")):
    n = 0
    for line in f.open(encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        for s in SIGS:
            if s in line:
                n += 1
                hits[s] = hits.get(s, 0) + 1
                break
    if n:
        tag_hits[f.stem] = n

print("=== 签名串命中 ===")
for s, c in sorted(hits.items(), key=lambda kv: -kv[1]):
    print(f"  {c:7,}  {s}")
print("\n=== 按桶 ===")
for t, c in sorted(tag_hits.items(), key=lambda kv: -kv[1]):
    print(f"  {c:7,}  {t}")

if not hits:
    print("\n⚠️ final6 里找不到这批小说的任何签名串 → 小说**不在**现有 SFT 数据里")
else:
    print(f"\n合计命中 {sum(tag_hits.values()):,} 条")
    #: 抽几条看是「问答形式」还是「创作形式」
    print("\n=== 命中样本（前 3 条，看形态）===")
    shown = 0
    for f in sorted(FINAL6.glob("*.jsonl")):
        for line in f.open(encoding="utf-8", errors="replace"):
            if any(s in line for s in SIGS):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                print(f"  [{f.stem}] prompt: {str(r.get('prompt'))[:100]}")
                print(f"           answer: {str(r.get('answer'))[:140]}")
                print()
                shown += 1
                break
        if shown >= 3:
            break
