# -*- coding: utf-8 -*-
"""画 README §6.1 那张 610 阶梯图（脚本口径，1 分/题）。

数据：2026-11-23 判据下的历史各臂 + V10（2026-11-24，210/610）。
用法：python ops/eval/_plot_610.py  → docs/figs/610-ladder.png
"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#: (臂名, 610 分, 标记 new/best/old)
DATA = [
    ("V10 (86.6% base · 344k×3)", 210, "new"),
    ("v8.15 (80% · 330k×2)", 233, "best"),
    ("v8.14 (80% · 323k×3)", 231, "old"),
    ("v4 (56.7% · 190k×5)", 218, "old"),
    ("v8.10 (80% · 281k×1)", 207, "old"),
    ("v6d (66.8% · 254k×1)", 206, "old"),
    ("v7b (74.8% · 307k×1)", 205, "old"),
    ("v6d_50 (50% · 254k×1)", 202, "old"),
    ("v8.3+extra (80% · 268k)", 202, "old"),
    ("v4plus (56.7% · v4+patch)", 199, "old"),
    ("v5 (56.7% · 221k×1)", 198, "old"),
    ("v8.3 (80% · 268k×1)", 197, "old"),
    ("v8.12 (80% · 300k×1)", 197, "old"),
    ("v8.13 (80% · 268k×1)", 194, "old"),
    ("v8.4 (60% · 280k×1)", 187, "old"),
    ("v6b (66.8% · 254k×1)", 184, "old"),
    ("v6 (66.8% · 254k×1)", 180, "old"),
    ("v8.8 (60% · 275k×1)", 178, "old"),
    ("v8.9 (80% · 294k×1)", 175, "old"),
]


def main() -> int:
    data = sorted(DATA, key=lambda r: -r[1])
    names = [r[0] for r in data]
    vals = [r[1] for r in data]
    colors = ["#c94f37" if k == "new" else ("#2f6f4e" if k == "best" else "#9bb7d4")
              for _, _, k in data]
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    y = range(len(names))
    ax.barh(y, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 1.2, i, str(v), va="center", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 255)
    ax.set_xlabel("610 script-graded score (1 point per item, 610 items)", fontsize=10)
    ax.set_title("610 model ladder — retired ruler, kept for provenance (2026-11-23 rubric)", fontsize=12)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.01, 0.005,
             "Red = V10 (2026-11-24). Green = best historical. Judge versions differ; the same "
             "answers moved ±20 across rubrics — reference only.", fontsize=7.5, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = pathlib.Path("docs/figs")
    out.mkdir(parents=True, exist_ok=True)
    p = out / "610-ladder.png"
    fig.savefig(p, dpi=170)
    print("saved", p, p.stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
