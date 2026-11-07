# -*- coding: utf-8 -*-
"""grad norm 分布：重启后新日志才有 gnorm 字段。看有没有尖峰。"""
import json
import pathlib

import numpy as np

rows = [json.loads(l) for l in
        pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()]
g = [(r["step"], r["gnorm"], r.get("profile"), r.get("bucket"))
     for r in rows if r.get("gnorm") is not None]
print("带 gnorm 的点 =%d（重启后才有）" % len(g))
v = np.array([x[1] for x in g])
print("中位 %.3f · 均值 %.3f · p90 %.3f · p99 %.3f · 最大 %.3f"
      % (np.median(v), v.mean(), np.percentile(v, 90), np.percentile(v, 99), v.max()))
print("裁剪阈值 = 1.0 ⇒ >1.0 的点 = %d 个（%.1f%%）"
      % ((v > 1.0).sum(), 100 * (v > 1.0).mean()))
print("尖峰 >2.0 = %d 个" % (v > 2.0).sum())
print("\n最大的 8 个：")
for st, gn, p, b in sorted(g, key=lambda x: -x[1])[:8]:
    print("  step %7d gnorm %6.3f  %-16s %s" % (st, gn, p or "?", b or "?"))
print("\n最近 5 个：")
for st, gn, p, b in g[-5:]:
    print("  step %7d gnorm %6.3f  %-16s %s" % (st, gn, p or "?", b or "?"))
