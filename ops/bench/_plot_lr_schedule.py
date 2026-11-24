# -*- coding: utf-8 -*-
"""画 PAPER §3.3 的学习率曲线（WSD：warmup 200 → 恒定 → 线性退火到 5% 地板）。

用法：python ops/bench/_plot_lr_schedule.py  → docs/figs/lr_schedule.png
"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TOTAL = 183_105
PEAK = 1.6e-4
WARM = 200
FLOOR = 0.05
PLANS = [(0.905, "#c94f37", "anneal from 90.5% (in force)"),
         (0.93, "#4a6fa5", "old plan: from 93%")]


def curve(b2: float):
    steps = np.arange(1, TOTAL + 1)
    frac = steps / TOTAL
    warm = np.minimum(1.0, steps / WARM)
    tail = np.where(frac >= b2, (frac - b2) / max(1e-9, 1 - b2), 0.0)
    return steps, PEAK * warm * np.maximum(FLOOR, 1.0 - tail)


def main() -> int:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for b2, color, label in PLANS:
        s, lr = curve(b2)
        ax.plot(s, lr, color=color, lw=2, label=label)
    ax.axhline(8e-6, color="#999", ls="--", lw=0.8)
    ax.text(5000, 1.1e-5, "5% floor = 8e-6", fontsize=8, color="#666")
    ax.set_xlabel("step")
    ax.set_ylabel("learning rate")
    ax.set_title("WSD schedule — warmup 200, peak 1.6e-4, linear decay to 5%")
    ax.set_xlim(0, TOTAL)
    ax.set_ylim(0, 1.8e-4)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    out = pathlib.Path("docs/figs")
    out.mkdir(parents=True, exist_ok=True)
    p = out / "lr_schedule.png"
    fig.savefig(p, dpi=170)
    print("saved", p, p.stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
