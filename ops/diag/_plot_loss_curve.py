# -*- coding: utf-8 -*-
"""002 loss 曲线（最终版）：散点 + 5k 中位 + 50k 平滑 + val 星标"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SRC = pathlib.Path(r"D:\from-laptop\_log002.jsonl")
rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
rows = [r for r in rows if 0 <= r["step"] <= 140000]
rows.sort(key=lambda r: r["step"])
steps = np.array([r["step"] for r in rows], float)
loss = np.array([r["loss"] for r in rows], float)
TOTAL = 183105

def window_stat(win, fn):
    xs, ys = [], []
    buf = []
    for r in rows:
        if buf and r["step"] - buf[0]["step"] >= win:
            xs.append(np.mean([b["step"] for b in buf]))
            ys.append(fn([b["loss"] for b in buf]))
            buf = []
        buf.append(r)
    return np.array(xs), np.array(ys)

x5, y5 = window_stat(5000, np.median)
x50, y50 = window_stat(50000, np.mean)

fig, ax = plt.subplots(figsize=(13, 5.8), dpi=150)
ax.scatter(steps, loss, s=1.4, color="#c3d4e3", alpha=0.20, edgecolors="none", label="单步 loss")
ax.plot(x5, y5, color="#5a8fb8", lw=1.2, label="5,000 步中位（受桶轮换影响）")
ax.plot(x50, y50, color="#1f4e79", lw=2.6, label="50,000 步均值（趋势）")

for frac, name in ((0.75, "75% · mid"), (0.93, "93% · lr 退火")):
    ax.axvline(TOTAL * frac, color="#999", ls="--", lw=1.0)
    ax.text(TOTAL * frac + 900, 5.0, name, rotation=90, va="top", fontsize=8, color="#666")

for s0, v0 in ((84500, 2.8461), (129000, 2.675)):
    ax.scatter([s0], [v0], marker="*", s=190, color="#f2a900", zorder=6, edgecolors="#333", linewidths=0.6)
    ax.annotate(f"val {v0:.3f}", (s0, v0), textcoords="offset points", xytext=(8, -13), fontsize=9, color="#8a6d00")

ax.annotate(f"{y50[0]:.2f}", (x50[0], y50[0]), textcoords="offset points", xytext=(6, 10), fontsize=9, color="#1f4e79")
ax.annotate(f"{y50[-1]:.2f}", (x50[-1], y50[-1]), textcoords="offset points", xytext=(-8, 10), fontsize=9, color="#1f4e79")

ax.set_xlim(0, TOTAL)
ax.set_ylim(0.6, 6.0)
ax.set_xlabel("step（总 183,105）")
ax.set_ylabel("loss")
ax.set_title(f"Laniakea-1.5B 预训练 loss · step {int(steps.max()):,}（{steps.max()/TOTAL*100:.1f}%）"
             f" · 已看 27.0B token", fontsize=12)
ax.grid(alpha=0.22, ls=":")
ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
ax2 = ax.twiny()
ax2.set_xlim(0, 36.0)
ax2.set_xlabel("已看 token（B）", fontsize=9)
fig.tight_layout()
out = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\docs\diag\loss_curve_20261121.png")
fig.savefig(out, bbox_inches="tight")
print(f"已写 {out} · 50k均值 {y50[0]:.3f} → {y50[-1]:.3f}")
