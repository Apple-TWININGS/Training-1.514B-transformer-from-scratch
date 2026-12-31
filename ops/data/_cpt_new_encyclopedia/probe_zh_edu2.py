# -*- coding: utf-8 -*-
"""Probe chinese-fineweb-edu-v2: sample rows, score/source/length stats."""
import sys, json, time, collections, statistics
import pyarrow.parquet as pq

p = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/new_src/zh_edu_v2/00000.parquet"
pf = pq.ParquetFile(p)
print("rows", pf.metadata.num_rows, "row_groups", pf.metadata.num_row_groups)
for i in [0, 1, 150, 300]:
    t = pf.read_row_group(i)
    print("=== rg", i, "rows", t.num_rows, "bytes", t.nbytes)
    for r in t.slice(0, 2).to_pylist():
        print("   ", {k: (v[:300] + "…" if isinstance(v, str) and len(v) > 300 else v) for k, v in r.items()})
# stats over first 12 row groups
srcs = collections.Counter(); scores = []; lens = []; rows = 0
for i in range(0, min(15, pf.metadata.num_row_groups)):
    t = pf.read_row_group(i, columns=["text", "score", "source"])
    rows += t.num_rows
    for r in t.to_pylist():
        srcs[r["source"]] += 1
        scores.append(r["score"])
        lens.append(len(r["text"] or ""))
print("sampled rows", rows)
print("sources:", srcs.most_common(12))
scores.sort(); lens.sort()
def q(a, p): return a[int(p * (len(a) - 1))]
print("score p01/p10/p50/p90/p99/min/max:", q(scores, .01), q(scores, .1), q(scores, .5), q(scores, .9), q(scores, .99), scores[0], scores[-1])
print("chars p01/p10/p50/p90/p99/min/max/mean:", q(lens, .01), q(lens, .1), q(lens, .5), q(lens, .9), q(lens, .99), lens[0], lens[-1], sum(lens) / len(lens))
print("chars<300:", sum(1 for x in lens if x < 300), " <200:", sum(1 for x in lens if x < 200), " <100:", sum(1 for x in lens if x < 100))
print("score<3:", sum(1 for x in scores if x < 3), " score<2:", sum(1 for x in scores if x < 2))
