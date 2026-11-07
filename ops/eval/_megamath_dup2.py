# -*- coding: utf-8 -*-
"""复查指定目录的块内/块间重复率（用于对比过滤前后）。

用法：python _megamath_dup2.py --dir /root/autodl-tmp/corpus-v21/megamath_f
"""
import argparse
import pathlib
import random

import numpy as np
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/root/autodl-tmp/corpus-v21/megamath_f")
ap.add_argument("--n", type=int, default=240)
a = ap.parse_args()

NB, BLOCK, SEED = a.n, 1024, 20261107
tk = Tokenizer.from_file("/root/autodl-tmp/tok65k/tokenizer.json")
d = pathlib.Path(a.dir)
ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > (1 << 20)]
if not ss:
    raise SystemExit("没有分片：%s" % d)
print("目录 %s · 分片 %d · 合计 %.2f GB" % (d, len(ss), sum(b.stat().st_size for b in ss) / 2**30))

rng = random.Random(SEED)
grams, runs = [], []
for _ in range(NB):
    sh = rng.choice(ss)
    sz = sh.stat().st_size // 2
    if sz <= BLOCK + 2:
        continue
    off = rng.randrange(0, sz - BLOCK - 1)
    mm = np.memmap(sh, dtype=np.uint16, mode="r")
    ids = np.asarray(mm[off:off + BLOCK], dtype=np.int64)
    del mm
    ids = ids[(ids != 0) & (ids != 1)]
    if len(ids) < 256:
        continue
    grams.append({ids[i:i + 13].tobytes() for i in range(len(ids) - 12)})
    best = 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            k = 0
            while j + k < len(ids) and ids[i + k] == ids[j + k]:
                k += 1
            best = max(best, k)
            if best > 1100:
                break
        if best > 1100:
            break
    runs.append(best)

n = len(grams)
print("有效块 %d" % n)
print("块内最长连续重复：中位 %d · p90 %d · 最大 %d"
      % (np.median(runs), np.percentile(runs, 90), max(runs)))
print("  >100 token 的块占比 %.1f%%" % (100 * np.mean(np.array(runs) > 100)))
js = []
for i in range(n):
    for j in range(i + 1, n):
        u = len(grams[i] | grams[j])
        if u:
            js.append(len(grams[i] & grams[j]) / u)
print("块间 13-gram Jaccard：中位 %.4f · p99 %.4f · ≥0.5 的对 %d"
      % (np.median(js), np.percentile(js, 99), sum(1 for x in js if x >= 0.5)))
