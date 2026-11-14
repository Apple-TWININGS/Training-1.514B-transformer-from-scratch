# -*- coding: utf-8 -*-
"""生成论文的三张图（2026-11-15）→ paper/figs/*.pdf"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\paper\figs")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 160, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})

#: ── 图 1：val loss vs token（真实读数，3-seed 中位）────────────────────
steps = [530, 563, 590, 595, 600, 605, 610, 615, 620]          # 单位 k
vals = [3.199, 3.383, 3.616, 3.0836, 3.1873, 3.3576, 3.4892, 3.2600, 3.1309]
tok = [s * 24576 / 1e9 for s in steps]

fig, ax = plt.subplots(figsize=(5.2, 2.9))
ax.plot(tok, vals, "o-", lw=1.6, ms=4, color="#1f77b4", label="3-seed median val loss")
ax.axvline(590 * 24576 / 1e9, color="#d62728", ls="--", lw=1.1)
ax.annotate("lr 1.5e-4 → 1.2e-4", xy=(590 * 24576 / 1e9, 3.60),
            xytext=(13.6, 3.53), fontsize=8, color="#d62728",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))
ax.axhline(3.084, color="#2ca02c", ls=":", lw=0.9)
ax.annotate("best 3.084 (595k)", xy=(14.6, 3.084), xytext=(15.0, 3.02),
            fontsize=7.5, color="#2ca02c")
ax.set_xlabel("tokens seen (B)")
ax.set_ylabel("validation loss (nat/token)")
ax.set_title("Validation loss and the second learning-rate intervention", fontsize=9.5)
ax.legend(loc="upper right", fontsize=7.5)
fig.tight_layout()
fig.savefig(OUT / "val_curve.pdf")
plt.close(fig)
print("图 1 ok")

#: ── 图 2：8-gram 重复率（同 sampler、不同 scope）──────────────────────
labels = ["65k corpus\n(trained on)", "v20 whole\ncorpus", "v20 minus\ncode",
          "v20 minus code\nand latex append"]
vals2 = [21.5, 9.2, 5.3, 2.8]
colors = ["#8c564b", "#1f77b4", "#4c9be8", "#a6cee3"]
fig, ax = plt.subplots(figsize=(4.6, 2.7))
bars = ax.bar(labels, vals2, color=colors, width=0.6)
for b, v in zip(bars, vals2):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v}%", ha="center", fontsize=8)
ax.set_ylabel("8-gram repetition (%)")
ax.set_ylim(0, 25)
ax.set_title("Repetition is a relative instrument, not a quality score", fontsize=9.5)
fig.tight_layout()
fig.savefig(OUT / "repetition.pdf")
plt.close(fig)
print("图 2 ok")

#: ── 图 3：吞吐瀑布（13,123 → 18,900 → 21,200）───────────────────────
fig, ax = plt.subplots(figsize=(5.2, 2.7))
stages = ["accum 1\nbaseline", "+ prefetch\n+ chunked CE\n+ compile",
          "+ no_sync\n+ accum 8"]
x = [0, 1, 2]
vals3 = [13123, 18900, 21200]
ax.bar(x, vals3, color=["#bbbbbb", "#1f77b4", "#2ca02c"], width=0.55)
for xi, v in zip(x, vals3):
    ax.text(xi, v + 350, f"{v:,}", ha="center", fontsize=8.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=7.5)
ax.set_ylabel("tokens/s")
ax.set_ylim(0, 24000)
ax.set_title("1.5B throughput: where the +62% came from", fontsize=9.5)
ax.annotate("", xy=(0.75, 18900), xytext=(0.25, 13123),
            arrowprops=dict(arrowstyle="->", color="#555", lw=0.9))
ax.annotate("+44%", xy=(0.5, 16500), fontsize=8, color="#555", ha="center")
ax.annotate("", xy=(1.75, 21200), xytext=(1.25, 18900),
            arrowprops=dict(arrowstyle="->", color="#555", lw=0.9))
ax.annotate("+12%", xy=(1.5, 19900), fontsize=8, color="#555", ha="center")
fig.tight_layout()
fig.savefig(OUT / "throughput.pdf")
plt.close(fig)
print("图 3 ok")
