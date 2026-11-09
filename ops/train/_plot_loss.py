# -*- coding: utf-8 -*-
"""画训练 loss 曲线：原始 + 平滑 + 分桶 + 关键事件标注。

为什么要分桶画：不同数据桶的固有熵差很大（code ~1.4 / math ~1.2 / zh_web ~4.2），
混在一起看会误判"loss 在上升"。分桶后才是真趋势。
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = pathlib.Path("D:/_work/loss_log.jsonl")
OUT = pathlib.Path("D:/my_projects/Training-a-transformer-from-scratch/docs/plots")
OUT.mkdir(parents=True, exist_ok=True)

#: 关键事件（step 由重启记录与日志推断）
EVENTS = [
    (0, "start"),
    (71200, "重启: bucket/gnorm 记录"),
    (95500, "重启: decay.math 1.5→1.0"),
    (137000, "重启: megamath 过滤 + 退火 v3"),
]

recs = []
for line in SRC.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    try:
        r = json.loads(line)
    except Exception:
        continue
    if "step" in r and "loss" in r:
        recs.append(r)
recs.sort(key=lambda r: r["step"])
step = np.array([r["step"] for r in recs], dtype=float)
loss = np.array([r["loss"] for r in recs], dtype=float)
print("记录 %d 条 · step %d-%d" % (len(recs), step.min(), step.max()))

#: EMA 平滑
def ema(x, alpha=0.02):
    out, v = np.empty_like(x), x[0]
    for i, xi in enumerate(x):
        v = alpha * xi + (1 - alpha) * v
        out[i] = v
    return out

sm = ema(loss)
win = 200
roll = np.convolve(loss, np.ones(win) / win, mode="valid")
rstep = step[win - 1:]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), height_ratios=[3, 2])

#: ── 上：全量原始 + 平滑 ──
ax1.plot(step, loss, lw=0.35, color="#9ecae1", alpha=0.7, label="原始 loss")
ax1.plot(step, sm, lw=1.8, color="#08519c", label="EMA(0.02) 平滑")
ax1.plot(rstep, roll, lw=1.2, color="#e6550d", ls="--", label="滑动均值(200)")
for s, name in EVENTS:
    if s <= step.max():
        ax1.axvline(s, color="#31a354", ls=":", lw=1.2)
        ax1.text(s, ax1.get_ylim()[1] * 0.97, " " + name, rotation=90,
                 va="top", fontsize=8, color="#31a354")
ax1.set_xlabel("step")
ax1.set_ylabel("loss")
ax1.set_title("1.5B 预训练 loss 曲线（全量 %d 步，%.2f%%）"
              % (int(step.max()), 100 * step.max() / 1_261_393))
ax1.legend(loc="upper right", fontsize=9)
ax1.grid(alpha=0.3)

#: ── 下：分桶滑动均值（只看有 bucket 标签的）──
buckets = {}
for r in recs:
    b = r.get("bucket")
    if b:
        buckets.setdefault(b, []).append((r["step"], r["loss"]))
colors = plt.cm.tab10(np.linspace(0, 1, 10))
for i, (b, v) in enumerate(sorted(buckets.items(), key=lambda kv: -len(kv[1]))):
    if len(v) < 60:
        continue
    v.sort()
    xs = np.array([x[0] for x in v], dtype=float)
    ys = np.array([x[1] for x in v], dtype=float)
    w = max(20, len(v) // 25)
    if len(ys) > w:
        ys_s = np.convolve(ys, np.ones(w) / w, mode="valid")
        xs_s = xs[w - 1:]
    else:
        ys_s, xs_s = ys, xs
    ax2.plot(xs_s, ys_s, lw=1.5, color=colors[i % 10],
             label="%s (n=%d)" % (b, len(v)))
ax2.axvline(137000, color="#31a354", ls=":", lw=1.2)
ax2.text(137000, ax2.get_ylim()[1] * 0.95, " megamath 过滤后", fontsize=8, color="#31a354")
ax2.set_xlabel("step")
ax2.set_ylabel("loss（桶内滑动均值）")
ax2.set_title("分桶 loss：过滤后各桶持平/微降（混在一起看会误判成上升）")
ax2.legend(loc="center right", fontsize=8)
ax2.grid(alpha=0.3)

fig.tight_layout()
png = OUT / "loss_curve_20261108.png"
fig.savefig(png, dpi=130)
print("写出", png)

#: 关键数字
for s, name in EVENTS[1:]:
    if s > step.min():
        a = loss[(step >= s - 3000) & (step < s)]
        b = loss[(step >= s) & (step < s + 3000)]
        if len(a) and len(b):
            print("  %-28s 前 %.3f -> 后 %.3f (%+.3f)" % (name, a.mean(), b.mean(), b.mean() - a.mean()))
