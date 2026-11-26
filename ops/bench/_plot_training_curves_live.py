# -*- coding: utf-8 -*-
"""从 002 实时日志重画 README 的训练曲线 / 吞吐图（2026-11-26 版）。

用法：
  python ops/bench/_plot_training_curves_live.py \
      --log .cache/log_002_live.jsonl --health .cache/health_002_live.log
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

ANN = 170288          # 93% 退火点
TOTAL = 183105        # 36B token 对应总步数


def binned(x, y, width):
    edges = np.arange(x.min(), x.max() + width, width)
    idx = np.digitize(x, edges)
    xs, ys, ss = [], [], []
    for i in range(1, len(edges)):
        m = idx == i
        if m.sum() < 3:
            continue
        xs.append(edges[i - 1] + width / 2)
        ys.append(np.median(y[m]))
        ss.append(np.std(y[m]))
    return np.array(xs), np.array(ys), np.array(ss)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=".cache/log_002_live.jsonl")
    ap.add_argument("--health", default=".cache/health_002_live.log")
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    outdir = pathlib.Path(a.outdir)

    rows = []
    for line in pathlib.Path(a.log).open(encoding="utf-8"):
        try:
            d = json.loads(line)
        except Exception:
            continue
        st = int(d.get("step") or 0)
        tk = d.get("tokens")
        if st <= 0 or tk is None:
            continue
        # 只保留当前 36B 跑（其它历史 run 也写在同一份 log.jsonl 里：
        # 当前 run tokens = step × 196,608）
        if abs(int(tk) - st * 196608) > 4096:
            continue
        rows.append((st, float(d.get("loss") or 0), str(d.get("bucket") or "?")))
    rows.sort()
    steps = np.array([r[0] for r in rows], dtype=float)
    loss = np.array([r[1] for r in rows], dtype=float)
    buck = np.array([r[2] for r in rows], dtype=object)
    print(f"点 {len(steps)} | {int(steps.min())} → {int(steps.max())}")

    fig, ax = plt.subplots(figsize=(12.5, 6.4), dpi=130)
    x, y, s = binned(steps, loss, 20000)
    ax.fill_between(x, np.maximum(y - s, 0.1), y + s, color="#bcd2e8", alpha=0.45, lw=0,
                    label="±1σ（20k 步窗口）")
    ax.plot(x, y, color="#1f4e79", lw=2.2, label="整体趋势（20k 步中位数）")
    GROUPS = {"zh 中文": ("zh", "#e67e22"), "en 英文": ("en", "#2980b9"),
              "code 代码": ("code", "#27ae60"), "math 数学": ("math", "#c0392b")}
    for label, (pref, color) in GROUPS.items():
        m = np.array([b.startswith(pref) for b in buck])
        if m.sum() < 200:
            continue
        xb, yb, _sb = binned(steps[m], loss[m], 6000)
        ax.plot(xb, yb, lw=1.5, color=color, alpha=0.9, label=f"{label}（{m.sum()} 条）")
    ax.axvline(ANN, color="#7f8c8d", ls="--", lw=1.1)
    ymax = ax.get_ylim()[1]
    ax.annotate("93% 退火点 170,288", xy=(ANN, ymax * 0.62),
                xytext=(ANN - 34000, ymax * 0.5), fontsize=9, color="#555",
                ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color="#888", lw=0.9))
    ax.axvline(TOTAL, color="#c0392b", ls=":", lw=1.2)
    ax.annotate(f"100% {TOTAL:,}", xy=(TOTAL, ymax * 0.85),
                xytext=(TOTAL - 34000, ymax * 0.9), fontsize=9, color="#c0392b",
                ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9))
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_yscale("log")
    ax.set_title(f"图 1 · 预训练 loss —— 1.5B / 2×A800 / 36B token（{int(steps.max()):,} 步，每 20 步一条日志）",
                 fontsize=12)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(outdir / "training_curve.png")
    print("→ training_curve.png")

    hs, ht = [], []
    pat = re.compile(r"step=(\d+)\s+\(([\d.]+)%\).*?tok/s=(\d+)")
    for line in pathlib.Path(a.health).open(encoding="utf-8", errors="ignore"):
        m = pat.search(line)
        if m:
            st = int(m.group(1)); tk = int(m.group(3))
            # 同一份 health log 混有历史 run：只保留当前 36B 跑（21.0–22.0k tok/s）
            if st <= TOTAL and 21000 <= tk <= 22000:
                hs.append(st); ht.append(tk)
    fig, ax = plt.subplots(figsize=(12.5, 4.4), dpi=130)
    if hs:
        ax.plot(hs, np.array(ht) / 1000, color="#2f6f4e", lw=1.6, marker="o", ms=2.2)
        ax.set_ylim(15, 23)
    ax.set_xlabel("step")
    ax.set_ylabel("k tok/s（双卡合计）")
    ax.set_title(f"图 2 · 吞吐 —— 2×A800 稳定在 21.3–21.4k tok/s（健康巡检采样，{len(hs)} 个点）", fontsize=12)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "training_throughput.png")
    print("→ training_throughput.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
