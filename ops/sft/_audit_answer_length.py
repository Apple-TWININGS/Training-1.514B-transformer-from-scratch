"""查 SFT 数据的答案长度分布——这直接决定模型「写多长就停」。

现象：s16arm11 只输出 20 token 就 EOS。
假设：SFT 答案中位数很短，模型学到「答完立刻结束」的行为。
"""
from __future__ import annotations

import json
import pathlib

SRC = pathlib.Path("/root/autodl-tmp/sft/pair_v8_clean.json")
if not SRC.is_file():
    SRC = pathlib.Path("/root/autodl-tmp/sft/pair_v7b.json")

d = json.loads(SRC.read_text(encoding="utf-8"))
rows = d["sft"]
print(f"{SRC.name}: {len(rows):,} 条")

import collections

lens = sorted(len(r["answer"]) for r in rows)
n = len(lens)


def pct(p: float) -> int:
    return lens[min(int(n * p), n - 1)]


print(f"\n答案字数分布：")
print(f"  p10 {pct(0.10):5d} · p50 {pct(0.50):5d} · p90 {pct(0.90):5d} · "
      f"p99 {pct(0.99):5d} · max {pct(1.0):6d}")
print(f"  平均 {sum(lens)//n:5d} 字")

buckets = collections.Counter()
for L in lens:
    if L < 30:
        buckets["<30 字（只够一句）"] += 1
    elif L < 100:
        buckets["30–100 字"] += 1
    elif L < 300:
        buckets["100–300 字"] += 1
    elif L < 800:
        buckets["300–800 字"] += 1
    else:
        buckets["≥800 字（长文）"] += 1
print(f"\n按长度分桶：")
for k, v in buckets.most_common():
    print(f"  {v:7,}  {v/n*100:5.1f}%  {k}")

#: 按 tag 看谁在拖短
print(f"\n各来源的中位答案长度（前 12）:")
by = collections.defaultdict(list)
for r in rows:
    by[r.get("tag") or "?"].append(len(r["answer"]))
for tag, L in sorted(by.items(), key=lambda kv: -len(kv[1]))[:12]:
    L = sorted(L)
    print(f"  {tag:24s} n={len(L):7,} · p50 {L[len(L)//2]:5d} · p90 {L[int(len(L)*0.9)]:6d}")

print(f"\n=== 结论 ===")
if pct(0.5) < 200:
    print(f"  🔴 中位答案只有 {pct(0.5)} 字 → 模型学到「说一两句就停」是正确行为")
    print(f"     arm 只输出 20 token 就 EOS，与此完全一致")
    print(f"  修法：")
    print(f"    ① 加入长文写作 SFT（小说/长报告/长解读），目标 3,000–5,000 条")
    print(f"    ② 或在 prompt 里显式要求长度（「不少于 500 字」），并配对应长答案样本")
else:
    print(f"  中位 {pct(0.5)} 字，不算短；需从其它角度查 EOS 过早的原因")
