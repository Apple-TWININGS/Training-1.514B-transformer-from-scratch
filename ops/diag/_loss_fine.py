# -*- coding: utf-8 -*-
"""精细版：只统计带 bucket 字段的日志（近 20 万步），看每个桶的真实趋势。"""
import collections
import io
import json
import statistics

LOG = "/root/autodl-tmp/ckpt_31b_v2/log.jsonl"
BIN = 25_000

rows = []
for line in io.open(LOG, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    try:
        d = json.loads(line)
    except Exception:
        continue
    if "bucket" in d and "loss" in d and d["loss"] == d["loss"]:
        rows.append(d)
print(f"带 bucket 的点 {len(rows):,} · step {rows[0]['step']:,} → {rows[-1]['step']:,}")

#: ① 每个桶的分窗中位数
by = collections.defaultdict(lambda: collections.defaultdict(list))
for d in rows:
    by[d["bucket"]][d["step"] // BIN].append(d["loss"])
print(f"\n{'桶':<16}" + "".join(f"{(k*BIN)//1000:>7}k" for k in range(min(by[b].keys()) if False else 0, 0)) )
for b, bins in sorted(by.items(), key=lambda kv: -sum(len(v) for v in kv[1].values())):
    ks = sorted(bins)
    if sum(len(v) for v in bins.values()) < 30:
        continue
    line = f"{b:<16}"
    vals = []
    for k in ks:
        vals.append(statistics.median(bins[k]))
        line += f"{vals[-1]:>8.2f}"
    trend = vals[-1] - vals[0] if len(vals) > 1 else 0
    line += f"   Δ{trend:+.2f}  区间 {ks[0]*BIN//1000}k–{ks[-1]*BIN//1000}k"
    print(line)

#: ② gnorm / lr
gn = [d.get("gnorm") for d in rows if d.get("gnorm") is not None]
lr = [d.get("lr") for d in rows if d.get("lr") is not None]
if gn:
    gn_s = sorted(gn)
    print(f"\ngnorm: p10 {gn_s[len(gn_s)//10]:.2f} · 中位 {statistics.median(gn_s):.2f} · "
          f"p99 {gn_s[int(len(gn_s)*0.99)]:.2f} · max {max(gn_s):.2f}")
if lr:
    print(f"lr: {sorted(set(round(x, 8) for x in lr))}")

#: ③ 全量窗口中位（不用 bucket，看整体）
allb = collections.defaultdict(list)
for line in io.open(LOG, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    try:
        d = json.loads(line)
    except Exception:
        continue
    if "loss" in d and d["loss"] == d["loss"]:
        allb[d["step"] // 100_000].append(d["loss"])
print("\n全量（100k 窗口中位）：")
print("  " + " · ".join(f"{k*100}k:{statistics.median(v):.2f}"
                        for k, v in sorted(allb.items())))
