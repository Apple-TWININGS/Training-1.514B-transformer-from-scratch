# -*- coding: utf-8 -*-
"""重画 training_curve.png：1.5B 预训练 loss + 事件竖线 + val 点（2026-11-13 17:35）

数据：docs/train/002-20261113/log.jsonl（每 50 步一点）与 val_trend.csv（819k token 口径）。
输出：training_curve.png（仓库根，覆盖旧的 8 月遗留图）
      docs/train/002-20261113/loss_curve.png（同内容，归档用）
"""
from __future__ import annotations

import collections
import csv
import io
import json
import pathlib
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

for _f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    try:
        matplotlib.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

REPO = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")
LOG = REPO / "docs/train/002-20261113/log.jsonl"
VAL = REPO / "docs/train/002-20261113/val_trend.csv"
EV = REPO / "docs/train/002-20261113/events.json"
BIN = 10_000

COLORS = {"mnbvc_clean": "#d62728", "code": "#1f77b4", "zh_web": "#ff7f0e",
          "math": "#2ca02c", "cot_math": "#9467bd", "en_edu": "#8c564b",
          "books_zh": "#17becf"}


def main():
    rows = []
    for line in io.open(LOG, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("loss") == d.get("loss"):
            rows.append(d)
    print(f"日志 {len(rows):,} 点 · step {rows[0]['step']:,} → {rows[-1]['step']:,}")

    bins = collections.defaultdict(list)
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in rows:
        k = d["step"] // BIN
        bins[k].append(d["loss"])
        b = d.get("bucket")
        if b in COLORS:
            per[b][k].append(d["loss"])

    fig, ax = plt.subplots(figsize=(14, 6.8))
    xs = sorted(bins)
    ax.plot([k * BIN for k in xs], [statistics.median(bins[k]) for k in xs],
            lw=1.9, color="black", label="全部桶中位")
    for b, dd in per.items():
        if len(dd) < 3:
            continue
        ks = sorted(dd)
        ax.plot([k * BIN for k in ks], [statistics.median(dd[k]) for k in ks],
                lw=1.2, alpha=0.85, color=COLORS[b], label=b)

    #: 事件竖线
    ylo, yhi = ax.get_ylim()
    try:
        ev = json.load(open(EV, encoding="utf-8"))["events"]
        for i, e in enumerate(sorted(ev, key=lambda x: x["step"])):
            ax.axvline(e["step"], color="#777", ls="--", lw=1.0, alpha=0.7)
            ypos = ylo + (0.04 + 0.085 * (i % 4)) * (yhi - ylo)
            ax.annotate(f"{e['label']}（{e['date'][:10]}）", xy=(e["step"], ypos),
                        xytext=(4, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color="#333",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    except Exception as exc:
        print("事件标注失败:", exc)

    #: val 点（819k token 口径，剔除异常行）
    vs, vv = [], []
    if VAL.is_file():
        with io.open(VAL, encoding="utf-8") as f:
            for r in csv.reader(f):
                if len(r) < 5:
                    continue
                try:
                    step, val = int(r[0]), float(r[1])
                except ValueError:
                    continue
                if len(r) > 6 and "OUTLIER" in r[6]:
                    continue
                if int(float(r[4] or 0)) < 800_000:      #: 只要 819k 口径
                    continue
                vs.append(step)
                vv.append(val)
    if vs:
        ax2 = ax.twinx()
        ax2.scatter(vs, vv, s=34, c="#e377c2", marker="D", zorder=5, label="val loss（819k）")
        ax2.set_ylabel("val loss（819,200 token）", color="#e377c2")
        ax2.tick_params(axis="y", colors="#e377c2")
        ax2.set_ylim(min(vv) - 0.08, max(vv) + 0.08)

    ax.set_xlabel("step")
    ax.set_ylabel("训练 loss（每 1 万步中位）")
    ax.set_title(f"1.5B 预训练：loss 与事件（{rows[-1]['step']:,} / 1,261,393 步）")
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    if vs:
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, ncol=6, loc="upper center",
                  bbox_to_anchor=(0.5, -0.10), frameon=False)
    else:
        ax.legend(fontsize=8, ncol=6, loc="upper center",
                  bbox_to_anchor=(0.5, -0.10), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    out1 = REPO / "training_curve.png"
    out2 = REPO / "docs/train/002-20261113/loss_curve.png"
    fig.savefig(out1, dpi=140)
    fig.savefig(out2, dpi=140)
    print(f"已写 {out1}")
    print(f"已写 {out2}")
    if vs:
        print(f"val 点 {len(vv)} 个 · 最新 {vv[-1]:.4f} @ {vs[-1]:,}")


if __name__ == "__main__":
    main()
