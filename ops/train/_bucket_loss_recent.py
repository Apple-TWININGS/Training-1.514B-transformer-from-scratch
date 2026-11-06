# -*- coding: utf-8 -*-
"""只看 v14.17 生效之后（step>=25000）的按 profile loss，判断有没有桶在塌。

为什么卡 25,000：最后一次重启用了 v14.17 权重表并对采样器快进到 25,000，
所以 **从 position 1 起就是 v14.17 的序列**；而 step<25,000 的 loss 是旧序列产生的，
用新序列去对齐它们是错的。
"""
import json
import pathlib
import statistics as st
from collections import defaultdict
import ast

REPLAY = pathlib.Path("/root/_replay_map.json")
LOGJ = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
CUT = 25000

blob = json.loads(REPLAY.read_text(encoding="utf-8"))
step2prof = {s: p for s, p, _ in blob["per_step"]}
print("重放到 step %d" % blob["target"])

losses = []
for line in LOGJ.read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        if int(r["step"]) >= CUT:
            losses.append((int(r["step"]), float(r["loss"])))

byp = defaultdict(list)
for s, l in losses:
    p = step2prof.get(s)
    if p:
        byp[p].append((s, l))

print("\n=== step>=%d 按 profile（%d 个日志点）===" % (CUT, len(losses)))
print("  %-18s %4s %8s %8s %8s %8s   %s" %
      ("profile", "n", "均值", "中位", "最小", "最大", "首次->末次"))
rows = []
for p, xs in byp.items():
    v = [l for _, l in xs]
    rows.append((st.mean(v), p, len(v), st.median(v), min(v), max(v),
                 xs[0], xs[-1], v))
rows.sort(reverse=True)
for mean, p, n, med, lo, hi, first, last, v in rows:
    half = len(v) // 2
    a = st.mean(v[:half]) if half else mean
    b = st.mean(v[half:]) if half else mean
    flag = "  🔴" if (mean < 2.0 and b < a - 0.5) else ""
    print("  %-18s %4d %8.3f %8.3f %8.3f %8.3f   %.2f->%.2f (%+.2f)%s"
          % (p, n, mean, med, lo, hi, a, b, b - a, flag))

print("\n=== 判定 ===")
low = [(p, mean, n) for mean, p, n, *_ in rows if mean < 2.0]
print("  均值 <2.0 的 profile：%s" % ([(p, round(m, 2)) for p, m, _ in low] or "无"))
drop = [(p, b - a) for mean, p, n, med, lo, hi, f, l, v in rows
        if len(v) >= 4 and (st.mean(v[len(v)//2:]) - st.mean(v[:len(v)//2])) < -0.5]
print("  后半段比前半段掉 >0.5 nat 的：%s" % ([(p, round(d, 2)) for p, d in drop] or "无"))
print("  ⚠️ 提示：code 类桶 loss 1.4-2.0 是**正常**（代码可预测性高），不是塌缩。")
