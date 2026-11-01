import collections
import glob
import json
import random

import numpy as np

#: 抽 3 个分片，看**文档内 8-gram 重复率**（复读最可能的来源：语料本身有重复段）
shards = sorted(glob.glob("/root/autodl-tmp/corpus-65k/*.bin"))[:3]
print("分片:", [s.split("/")[-1] for s in shards])

rng = random.Random(0)
total_docs = rep_docs = 0
ratios = []
samples = []
for s in shards:
    a = np.fromfile(s, dtype=np.uint16)
    #: 每 4096 token 当一篇（粗切，够用）
    for i in range(0, min(len(a), 200_000), 4096):
        ids = a[i:i + 4096].tolist()
        if len(ids) < 200:
            continue
        text = "".join(chr(x) if 32 <= x < 0x7F else "·" for x in ids[:0])  # token 层不好转字，直接用 id 序列
        grams = [tuple(ids[j:j + 8]) for j in range(len(ids) - 7)]
        if not grams:
            continue
        c = collections.Counter(grams)
        top = c.most_common(1)[0][1]
        ratio = 1 - len(c) / len(grams)
        total_docs += 1
        ratios.append(ratio)
        if ratio > 0.02 or top > 8:
            rep_docs += 1
            if len(samples) < 3:
                samples.append((s.split("/")[-1], i, round(ratio, 3), top))

print(f"抽样文档 {total_docs} · 明显重复 {rep_docs} ({rep_docs/max(1,total_docs)*100:.1f}%)")
print(f"8-gram 重复率 中位 {np.median(ratios):.4f} · 均值 {np.mean(ratios):.4f} · P95 {np.percentile(ratios,95):.4f}")
for x in samples:
    print("  重复样例:", x)
