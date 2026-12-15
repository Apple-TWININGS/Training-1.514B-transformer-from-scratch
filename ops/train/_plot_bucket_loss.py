# -*- coding: utf-8 -*-
"""002 各桶训练 loss 趋势图（当前 fixed6 14 桶）。

log.jsonl 里混有旧 run 的同 step 行：按 step 保留最后一次出现（当前 run）。
每桶按 2,000 步分箱取均值，叠加原始散点。
用法：python ops/train/_plot_bucket_loss.py \
    --log .cache/ckpt_a3_log_latest.jsonl \
    --out docs/train/bucket_loss_trend_20261216.png \
    --md docs/train/bucket_loss_trend_20261216.md
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

START = 208010
BIN = 2000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=".cache/ckpt_a3_log_latest.jsonl")
    ap.add_argument("--out", default="docs/train/bucket_loss_trend_20261216.png")
    ap.add_argument("--md", default="docs/train/bucket_loss_trend_20261216.md")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.log, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r["step"] >= START]
    by = {}
    for r in rows:
        by[r["step"]] = r
    rs = [by[k] for k in sorted(by)]
    byb = collections.defaultdict(list)
    for r in rs:
        byb[r["bucket"]].append(r)
    names = sorted(byb, key=lambda b: -len(byb[b]))
    print("run points", len(rs), "steps", rs[0]["step"], "→", rs[-1]["step"], "buckets", len(names))

    fig, axes = plt.subplots(4, 4, figsize=(16, 11), sharex=True, sharey=True)
    axes = axes.ravel()
    minv, maxv = 9, -9
    stats = []
    for i, b in enumerate(names):
        br = byb[b]
        xs = [r["step"] for r in br]
        ls = [r["loss"] for r in br]
        bins = collections.defaultdict(list)
        for r in br:
            bins[(r["step"] - START) // BIN].append(r["loss"])
        bx = [START + (bi + 0.5) * BIN for bi in sorted(bins)]
        bl = [statistics.mean(bins[bi]) for bi in sorted(bins)]
        minv = min(minv, min(bl))
        maxv = max(maxv, max(bl))
        ax = axes[i]
        ax.scatter(xs, ls, s=5, alpha=0.15, color="#777777")
        ax.plot(bx, bl, color="#1f77b4", lw=2, marker="o", ms=3.5)
        early = [r["loss"] for r in br if r["step"] < 213010]
        late = [r["loss"] for r in br if r["step"] >= 223510]
        delta = (statistics.mean(late) - statistics.mean(early)) if early and late else float("nan")
        stats.append((b, len(br), statistics.mean(early) if early else float("nan"),
                      statistics.mean(late) if late else float("nan"), delta))
        ax.set_title(f"{b}  n={len(br)}  Δ={delta:+.3f}", fontsize=11)
        ax.grid(alpha=0.25)
        ax.set_xlim(207500, 229500)
        ax.tick_params(labelsize=9)
        if i % 4 == 0:
            ax.set_ylabel("loss (CE)", fontsize=10)
        if i >= 10:
            ax.set_xlabel("step", fontsize=10)
    for j in range(len(names), len(axes)):
        axes[j].axis("off")
    lo = max(1.0, minv - 0.15)
    hi = maxv + 0.15
    for ax in axes[:len(names)]:
        ax.set_ylim(lo, hi)
    fig.suptitle(f"002 fixed6 各桶训练 loss 趋势（step {rs[0]['step']:,}–{rs[-1]['step']:,}；2,000 步分箱均值 + 原始点）",
                 fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    outp = pathlib.Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outp, dpi=150)
    print("saved", outp)

    lines = ["# 002 各桶 loss 趋势（2026-12-16 06:40）\n",
             f"- 数据：`{a.log}` 当前 run（{rs[0]['step']}–{rs[-1]['step']}，{len(rs)} 点，14 桶；按 step 保留最后一次出现）",
             "- 早期=208,010–213,009；晚期=223,510–{last}；2,000 步分箱均值见 PNG。\n".format(last=rs[-1]["step"]),
             "| 桶 | n | 早期 | 晚期 | Δ(晚−早) |",
             "|---|---:|---:|---:|---:|"]
    for b, n, e, l, d in stats:
        lines.append(f"| {b} | {n} | {e:.3f} | {l:.3f} | {d:+.3f} |")
    pathlib.Path(a.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", a.md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
