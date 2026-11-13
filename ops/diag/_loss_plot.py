# -*- coding: utf-8 -*-
"""画 loss 曲线并标注事件竖线（2026-11-13）

背景：11-11 02:14 换清洗桶让 mnbvc_clean/ultrafine_zh 的 loss **台阶式上跳**，
三个月后回看极容易被当成"训练变差"重新查一遍。事件写进 events.json，图上画竖线。

用法：
    python ops/diag/_loss_plot.py --log <log.jsonl> --events <events.json> --out <png>
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

for _f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC"):
    try:
        matplotlib.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

COLORS = {"mnbvc_clean": "#d62728", "code": "#1f77b4", "zh_web": "#ff7f0e",
          "math": "#2ca02c", "cot_math": "#9467bd", "ultrafine_zh": "#8c564b"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", type=int, default=10000)
    a = ap.parse_args()

    rows = []
    for line in open(a.log, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("loss") == d.get("loss") and "step" in d:
            rows.append(d)
    print(f"日志 {len(rows):,} 点 · step {rows[0]['step']:,} → {rows[-1]['step']:,}")

    bins = collections.defaultdict(list)
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in rows:
        k = d["step"] // a.bin
        bins[k].append(d["loss"])
        b = d.get("bucket")
        if b in COLORS:
            per[b][k].append(d["loss"])

    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    xs = sorted(bins)
    ax.plot([k * a.bin for k in xs], [statistics.median(bins[k]) for k in xs],
            lw=1.8, color="black", label="全部桶中位")
    for b, dd in per.items():
        if len(dd) < 3:
            continue
        ks = sorted(dd)
        ax.plot([k * a.bin for k in ks], [statistics.median(dd[k]) for k in ks],
                lw=1.2, alpha=0.85, color=COLORS[b], label=b)

    ev = json.load(open(a.events, encoding="utf-8"))["events"]
    ylo, yhi = ax.get_ylim()
    for i, e in enumerate(sorted(ev, key=lambda x: x["step"])):
        ax.axvline(e["step"], color="#777", ls="--", lw=1.0, alpha=0.75)
        ypos = yhi - (0.04 + 0.085 * (i % 5)) * (yhi - ylo)
        ax.annotate(f"{e['label']}（{e['date'][:10]}）", xy=(e["step"], ypos),
                    xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=7.5, color="#333",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))

    ax.set_xlabel("step")
    ax.set_ylabel("loss（每 1 万步中位）")
    ax.set_title("1.5B 预训练 loss · 事件竖线（换桶 / 改 lr / 停机扩容）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=140)
    print(f"已写 {a.out}")


if __name__ == "__main__":
    main()
