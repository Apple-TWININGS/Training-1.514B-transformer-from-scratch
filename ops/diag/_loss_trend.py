# -*- coding: utf-8 -*-
"""分析预训练 loss 趋势：分桶、分段、斜率（2026-11-12）

背景：用户看到 `loss 3.64（mnbvc_clean）` 觉得"没怎么降"。
关键事实：**日志里的 loss 是单个 micro-batch 的值，而 bucket 每步都在换**
（math / arxiv_ml / mnbvc_clean / ultrafine_zh …），不同桶的熵差很大，
逐点看必然"忽高忽低"，看起来像没降。要把同桶的点连起来看。
"""
import collections
import io
import json
import statistics
import sys

LOG = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/ckpt_31b_v2/log.jsonl"
WINDOW = 50_000

rows = []
for line in io.open(LOG, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    try:
        d = json.loads(line)
    except Exception:
        continue
    if "loss" in d and d["loss"] == d["loss"]:      # 排除 nan
        rows.append(d)
print(f"日志 {len(rows):,} 点 · step {rows[0]['step']:,} → {rows[-1]['step']:,}")

#: ① 按桶统计（同桶比较才有意义）
by_bucket = collections.defaultdict(list)
for d in rows:
    by_bucket[d.get("bucket", "?")].append(d)

print(f"\n{'桶':<18}{'点数':>7}{'首段loss':>10}{'末段loss':>10}{'变化':>9}")
buckets = sorted(by_bucket.items(), key=lambda kv: -len(kv[1]))
for b, ds in buckets:
    if len(ds) < 10:
        continue
    k = max(1, len(ds) // 10)
    first = statistics.median(x["loss"] for x in ds[:k])
    last = statistics.median(x["loss"] for x in ds[-k:])
    print(f"{b:<18}{len(ds):>7}{first:>10.3f}{last:>10.3f}{(last-first)/first*100:>8.1f}%")

#: ② 分窗口（所有桶混合，但用中位数抗桶间波动）
print(f"\n{'step 区间':<22}{'点数':>7}{'中位loss':>10}{'均值':>9}")
first_step = rows[0]["step"]
bins = collections.defaultdict(list)
for d in rows:
    b = d["step"] // WINDOW
    bins[b].append(d["loss"])
keys = sorted(bins)
for b in keys:
    lo, hi = b * WINDOW, (b + 1) * WINDOW
    v = bins[b]
    print(f"{lo//1000:>4}k–{hi//1000:<4}k{len(v):>12}{statistics.median(v):>10.3f}{statistics.mean(v):>9.3f}")

#: ③ 线性斜率（最小二乘，对全量点）
n = len(rows)
xs = [d["step"] / 1e6 for d in rows]
ys = [d["loss"] for d in rows]
mx, my = sum(xs) / n, sum(ys) / n
num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
den = sum((x - mx) ** 2 for x in xs)
slope = num / den if den else 0
print(f"\n全量线性斜率：{slope:+.4f} loss / 百万 step")
print(f"  含义：每 100 万 step 变化 {slope:+.4f}；按 24,576 token/step，"
      f"每 10 亿 token 变化 {slope * 1e6 / (24576 * 1e6 / 1e9) * 1:+.4f}")

#: ④ 分桶斜率（同桶内）
print(f"\n{'桶':<18}{'斜率/百万step':>15}{'折合 10 亿 token':>18}")
for b, ds in buckets:
    if len(ds) < 200:
        continue
    xs2 = [d["step"] / 1e6 for d in ds]
    ys2 = [d["loss"] for d in ds]
    mx2, my2 = sum(xs2) / len(xs2), sum(ys2) / len(ys2)
    num2 = sum((x - mx2) * (y - my2) for x, y in zip(xs2, ys2))
    den2 = sum((x - mx2) ** 2 for x in xs2)
    s = num2 / den2 if den2 else 0
    per_b = s * 1e6 / (24576 * 1e6 / 1e9)
    print(f"{b:<18}{s:>+15.4f}{per_b:>+18.4f}")
