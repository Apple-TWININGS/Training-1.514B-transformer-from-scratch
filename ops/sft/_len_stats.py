# -*- coding: utf-8 -*-
"""统计 v7 训练集的 token 长度分布与截断比例（2026-11-21）"""
import json
import random
import statistics
import sys

from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
SRC = "/root/autodl-tmp/sft/v7.jsonl"
tok = Tokenizer.from_file(TOK)

rows = []
with open(SRC, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))
random.Random(0).shuffle(rows)
sample = rows[:5000]

lens, over = [], {"1024": 0, "1536": 0, "2048": 0}
for r in sample:
    n = len(tok.encode(str(r.get("prompt", "")) + str(r.get("answer", ""))).ids)
    lens.append(n)
    for k in over:
        if n > int(k):
            over[k] += 1

lens.sort()
def pct(p):
    return lens[min(len(lens) - 1, int(len(lens) * p))]

print(f"样本 {len(sample)} 条")
print(f"  p50={pct(0.50)}  p90={pct(0.90)}  p95={pct(0.95)}  p99={pct(0.99)}  max={lens[-1]}  中位均值={statistics.mean(lens):.0f}")
for k, v in over.items():
    print(f"  超过 {k} token 的比例：{v/len(sample)*100:.1f}%")
