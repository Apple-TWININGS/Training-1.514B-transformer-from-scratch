# -*- coding: utf-8 -*-
"""画 README 里那张 Chat-37 行为图（16 个 SFT 臂 × 4 个指标）。

数据来源：docs/reports/九题探针-20261123.md + .cache/chat37/*.json（2026-11-23 判据）
用法：python ops/eval/_plot_chat37.py   → docs/figs/chat37-arms.png
"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#: (臂名, 共情%, 跑题%, 机器腔%, 口语度, 书信 x/30)
DATA = [
    ("v4 + chatpatch", 80.0, 19.4, 2.8, 0.33, ""),
    ("v6d (s16 recipe)", 80.0, 13.9, 2.8, 0.39, ""),
    ("v7b", 80.0, 5.6, 8.3, 0.22, ""),
    ("v9", 80.0, 22.2, 2.8, 0.30, "1/30"),
    ("v814", 60.0, 16.7, 8.3, 0.43, "1/30"),
    ("soft_v5", 60.0, 25.0, 2.8, 0.14, ""),
    ("soft_v5 + patch", 60.0, 27.8, 0.0, 0.34, ""),
    ("v4", 60.0, 11.1, 8.3, 0.11, ""),
    ("v4plus", 60.0, 5.6, 2.8, 0.13, ""),
    ("v812", 60.0, 16.7, 11.1, 0.32, "0/30"),
    ("v810", 40.0, 22.2, 11.1, 0.31, "1/30"),
    ("v6d", 40.0, 11.1, 2.8, 0.18, ""),
    ("v813", 40.0, 22.2, 8.3, 0.44, "0/30"),
    ("v88", 40.0, 22.2, 0.0, 0.38, "0/30"),
    ("v815", 20.0, 27.8, 5.6, 0.44, "0/30"),
    ("v89", 0.0, 36.1, 5.6, 0.26, "2/30"),
]


def main() -> int:
    data = sorted(DATA, key=lambda r: (-r[1], -r[4]))
    names = [r[0] + (f"  · letters {r[5]}" if r[5] else "") for r in data]
    emp = [r[1] for r in data]
    off = [r[2] for r in data]
    rob = [r[3] for r in data]
    ora = [r[4] for r in data]
    fig, ax = plt.subplots(1, 4, figsize=(13.5, 5.2), sharey=True)
    y = range(len(names))
    ax[0].barh(y, emp, color="#2f6f4e"); ax[0].set_title("Empathy hit-rate (↑, 5 items × 20 pp)", fontsize=10)
    ax[1].barh(y, off, color="#c94f37"); ax[1].set_title("Off-topic (↓)", fontsize=10)
    ax[2].barh(y, rob, color="#8a6d3b"); ax[2].set_title("Robotic phrasing (↓)", fontsize=10)
    ax[3].barh(y, ora, color="#4a6fa5"); ax[3].set_title("Orality 0–1 (↑)", fontsize=10)
    ax[0].set_yticks(list(y)); ax[0].set_yticklabels(names, fontsize=9)
    ax[0].invert_yaxis()
    for a in ax:
        a.grid(axis="x", alpha=0.25); a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.suptitle("Chat-37 behavioural rulers — 16 SFT arms (37 prompts, 5 distress items)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = pathlib.Path("docs/figs"); out.mkdir(parents=True, exist_ok=True)
    p = out / "chat37-arms.png"
    fig.savefig(p, dpi=170)
    print("saved", p, p.stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
