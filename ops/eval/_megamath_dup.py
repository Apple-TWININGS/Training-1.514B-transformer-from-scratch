# -*- coding: utf-8 -*-
"""megamath 内部近重复率：低 loss 到底是"数学好懂"还是"同一题反复出现"。

判据：
  · 抽 240 个 1024-token 块，两两算 13-gram Jaccard
  · Jaccard ≥0.5 的块对 = 近重复；≥0.8 = 几乎同文
  · 另算块内 rep3/rep4（同段内重复）
"""
import pathlib
import random
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
PROF = "megamath"
NB, BLOCK, SEED = 240, 1024, 20261107
tk = Tokenizer.from_file(TOK)

ss = []
for root in (NEW, V20):
    d = root / PROF
    if d.is_dir():
        ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > (1 << 20)]
        if ss:
            print("分片目录:", d, "· 分片数", len(ss),
                  "· 合计 %.2f GB" % (sum(b.stat().st_size for b in ss) / 2**30))
            break
if not ss:
    raise SystemExit("没找到 megamath 分片")

rng = random.Random(SEED)
grams = []
reps3, reps4, runs = [], [], []
for _ in range(NB):
    sh = rng.choice(ss)
    sz = sh.stat().st_size // 2
    off = rng.randrange(0, sz - BLOCK - 1)
    mm = np.memmap(sh, dtype=np.uint16, mode="r")
    ids = np.asarray(mm[off:off + BLOCK], dtype=np.int64)
    del mm
    ids = ids[(ids != 0) & (ids != 1)]
    if len(ids) < 256:
        continue
    g = {ids[i:i + 13].tobytes() for i in range(len(ids) - 12)}
    grams.append(g)
    for k, sink in ((3, reps3), (4, reps4)):
        if len(ids) > k:
            v = np.lib.stride_tricks.sliding_window_view(ids, k)
            sink.append(1.0 - np.unique(v, axis=0).shape[0] / v.shape[0])
    #: 最长连续重复
    best = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            k = 0
            while j + k < len(ids) and ids[i + k] == ids[j + k]:
                k += 1
            best = max(best, k)
            if best > 200:
                break
        if best > 200:
            break
    runs.append(best)

n = len(grams)
print("有效块 =", n)
print("块内 rep3 均值 %.3f · rep4 均值 %.3f" % (np.mean(reps3), np.mean(reps4)))
print("块内最长连续重复：中位 %d · p90 %d · 最大 %d"
      % (np.median(runs), np.percentile(runs, 90), max(runs)))

pairs, hi, vhi = 0, 0, 0
js = []
for i in range(n):
    for j in range(i + 1, n):
        u = len(grams[i] | grams[j])
        if not u:
            continue
        x = len(grams[i] & grams[j]) / u
        pairs += 1
        js.append(x)
        if x >= 0.5:
            hi += 1
        if x >= 0.8:
            vhi += 1
print("\n块间 13-gram Jaccard：比较 %d 对" % pairs)
print("  中位 %.4f · 均值 %.4f · p99 %.4f · 最大 %.4f"
      % (np.median(js), np.mean(js), np.percentile(js, 99), max(js)))
print("  ≥0.5（近重复）%d 对 = %.3f%%" % (hi, 100 * hi / max(1, pairs)))
print("  ≥0.8（几乎同文）%d 对 = %.3f%%" % (vhi, 100 * vhi / max(1, pairs)))
