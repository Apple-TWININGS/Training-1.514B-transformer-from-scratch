# -*- coding: utf-8 -*-
"""Full-shard census of sources/scores/lengths for chinese-fineweb-edu-v2 shard."""
import sys, collections, time, re
import pyarrow.parquet as pq

p = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/new_src/zh_edu_v2/00000.parquet"
pf = pq.ParquetFile(p)
t0 = time.time()
src = collections.Counter(); src_chars = collections.Counter(); src_score = collections.Counter()
score_hist = collections.Counter()
n = 0
lens = []
fffd = 0; ctrl = 0; nonzh = 0
char_total = 0
for b in pf.iter_batches(batch_size=4096, columns=["source", "score"]):
    ss = b.column(0).to_pylist(); sc = b.column(1).to_pylist()
    for s, v in zip(ss, sc):
        src[s] += 1
        src_score[s] += v
        score_hist[round(v, 2)] += 1
    n += len(ss)
print("rows:", n, "sources:", src.most_common(20), "elapsed", time.time() - t0)
for s, c in src.most_common(20):
    print(f"  {s}: n={c} mean_score={src_score[s]/c:.4f}")
print("score min bucket", min(score_hist), "max", max(score_hist), "top", score_hist.most_common(8))

t0 = time.time()
for b in pf.iter_batches(batch_size=2048, columns=["text"]):
    for t in b.column(0).to_pylist():
        t = t or ""
        L = len(t)
        char_total += L
        lens.append(L)
print("chars total:", char_total, "mean", char_total / max(1, len(lens)), "elapsed", time.time() - t0)
lens.sort()
def q(a, p): return a[int(p * (len(a) - 1))]
print("chars p01/p05/p10/p25/p50/p75/p90/p95/p99/max:", q(lens, .01), q(lens, .05), q(lens, .1), q(lens, .25), q(lens, .5), q(lens, .75), q(lens, .9), q(lens, .95), q(lens, .99), lens[-1])
print("<200:", sum(1 for x in lens if x < 200), "<300:", sum(1 for x in lens if x < 300), "<500:", sum(1 for x in lens if x < 500), ">50000:", sum(1 for x in lens if x > 50000))
