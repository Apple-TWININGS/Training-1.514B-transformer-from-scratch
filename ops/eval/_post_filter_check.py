# -*- coding: utf-8 -*-
"""重启后（step>=111000）各桶的 loss，重点看 math/megamath 是否回升。"""
import json
import pathlib
import statistics as st
from collections import defaultdict

rows = [json.loads(l) for l in
        pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()]
new = [r for r in rows if int(r["step"]) >= 111000 and r.get("bucket")]
print("重启后（>=111000）带桶标签的点 = %d" % len(new))

by = defaultdict(list)
for r in new:
    by[(r.get("bucket"), r.get("profile"))].append(float(r["loss"]))
print("\n  %-14s %-16s %4s %8s %8s %8s" % ("bucket", "profile", "n", "均值", "最小", "最大"))
for (b, p), v in sorted(by.items(), key=lambda kv: -len(kv[1])):
    print("  %-14s %-16s %4d %8.3f %8.3f %8.3f" % (b, p or "?", len(v), st.mean(v), min(v), max(v)))

m = [(r["step"], float(r["loss"])) for r in new if r.get("profile") == "megamath"]
print("\n=== math/megamath（过滤后数据）%d 个点 ===" % len(m))
for s, l in m:
    print("  step %7d  loss %6.4f" % (s, l))
if m:
    v = [l for _, l in m]
    print("  均值 %.3f（过滤前是 0.933）· 最小 %.3f（过滤前 0.535）" % (st.mean(v), min(v)))
else:
    print("  重启后还没轮到 math 桶（一个 buffer = 651 步，8% 配额约每 12 个 buffer 出现一次）")
