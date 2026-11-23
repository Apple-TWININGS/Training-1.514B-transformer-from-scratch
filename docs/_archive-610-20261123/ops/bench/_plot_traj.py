# -*- coding: utf-8 -*-
"""画 checkpoint 轨迹图（2026-11-18）

左：能力（610 分）随**基座预训练量**走 —— base 点成一条线，SFT 点在同 x 上抬高一截，
    能直接看出「每多训 N B token / 每做一轮 SFT，能力抬多少」。
右：v5 的 SFT 中途 checkpoint（9240 / 18480 / 27710 步）——「评测在训练回路里」。

数据：docs/bench/traj610.json（由 ops/bench/_traj_eval.py 追加）
产出：docs/bench/traj610.png
"""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRAJ = ROOT / "docs" / "bench" / "traj610.json"
OUT = ROOT / "docs" / "bench" / "traj610.png"

for _f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
    try:
        matplotlib.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

C_BASE, C_SFT, C_OLD = "#4C72B0", "#C0392B", "#999999"


def main() -> None:
    d = json.loads(TRAJ.read_text(encoding="utf-8"))
    pts = [p for p in d["points"] if p.get("tokens_b")]
    base = sorted([p for p in pts if p["kind"] == "base"], key=lambda p: p["tokens_b"])
    sft = sorted([p for p in pts if p["kind"] == "sft"], key=lambda p: p["tokens_b"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2),
                                   gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.22})

    # ---------------- 左：能力 vs 预训练量 ----------------
    if base:
        ax1.plot([p["tokens_b"] for p in base], [p["total"] for p in base],
                 "-o", color=C_BASE, lw=2.2, ms=9, label="未 SFT 的基座（base）", zorder=3)
        for p in base:
            ax1.annotate(f"{p['total']}", (p["tokens_b"], p["total"]),
                         textcoords="offset points", xytext=(0, -16), ha="center",
                         fontsize=9.5, color=C_BASE)
    #: 同一预训练量上的 SFT 点：用竖线连起来，高度差 = SFT 的贡献
    for p in sft:
        ax1.plot([p["tokens_b"], p["tokens_b"]], [0, p["total"]], color=C_SFT, alpha=0.18, lw=1.2, zorder=1)
    ax1.plot([p["tokens_b"] for p in sft], [p["total"] for p in sft],
             "o", color=C_SFT, ms=11, label="SFT 版本（sft_v*）", zorder=4)
    #: 同一 x 上的多个 SFT 点，标签要错开（否则 v1/v2/v3 会叠在一起）
    import collections as _c
    groups = _c.defaultdict(list)
    for p in sft:
        groups[p["tokens_b"]].append(p)
    for _x, g in groups.items():
        g.sort(key=lambda p: p["total"])
        for i, p in enumerate(g):
            dx, dy = (9, 6) if len(g) == 1 else (12 + 6 * (i % 2), -6 + 15 * i)
            ax1.annotate(f"{p['label'].replace('sft_', '')} {p['total']}",
                         (p["tokens_b"], p["total"]), textcoords="offset points",
                         xytext=(dx, dy), fontsize=9.5, color=C_SFT)

    ax1.set_xlabel("基座预训练量（B token，1.5B 模型 / 36B 预算）", fontsize=11)
    ax1.set_ylabel("610 分（判据 v5.6，个别点标旧判据）", fontsize=11)
    ax1.set_title("能力随预训练量的轨迹：每多训 2.5B token 抬多少、SFT 再抬多少", fontsize=12.5)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=9.5, loc="lower right")
    ax1.set_xlim(17.2, 22.4)
    ax1.set_ylim(0, 240)

    # ---------------- 右：v5 的 SFT 中途点 ----------------
    v5 = sorted([p for p in pts if p["label"].startswith("sft_v5")], key=lambda p: p.get("sft_step") or 0)
    if v5:
        xs = [p.get("sft_step") or 0 for p in v5]
        ys = [p["total"] for p in v5]
        ax2.plot(xs, ys, "-o", color=C_SFT, lw=2.2, ms=9)
        for p in v5:
            ax2.annotate(f"{p['total']}", (p.get("sft_step") or 0, p["total"]),
                         textcoords="offset points", xytext=(0, 9), ha="center", fontsize=10)
        ax2.axhline(209, color=C_OLD, ls="--", lw=1.2)
        ax2.annotate("v4 = 209（换数据前的上一版）", (max(xs) * 0.02, 211), fontsize=9, color="#666")
        ax2.set_title("v5：评测跟着训练走（SFT 中途 checkpoint）", fontsize=12.5)
        ax2.set_xlabel("SFT 步数（27,710 步 = 1 epoch / 221,682 行）", fontsize=11)
        ax2.set_ylabel("610 分", fontsize=11)
        ax2.grid(alpha=0.25)
        ax2.set_xticks(xs)
        ax2.set_xticklabels([f"{x:,}" for x in xs])
    else:
        ax2.text(0.5, 0.5, "v5 的中途 checkpoint 还没评\n（训练结束后跑 _traj_eval.py）",
                 ha="center", va="center", fontsize=12, color="#888", transform=ax2.transAxes)
        ax2.set_axis_off()

    fig.suptitle("1.5B：把评测接进训练回路 —— 能力轨迹（2026-11-18）", fontsize=14, y=0.99)
    fig.text(0.5, 0.015,
             "数据 docs/bench/traj610.json · base 点未 SFT、sft 点为该基座上的 SFT 版本；"
             "图中数值逐点标 judge，跨判据版本不可比。右图灰虚线 = v4 的 209。",
             ha="center", fontsize=8.6, color="#444")
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"已写 {OUT}")
    for p in sorted(pts, key=lambda x: (x["tokens_b"], x.get("sft_step") or 0)):
        print(f"  {p['label']:16s} x={p['tokens_b']:5.2f}B  sft_step={p.get('sft_step')}  "
              f"{p['total']:3d}/610  judge={p['judge']}")


if __name__ == "__main__":
    main()
