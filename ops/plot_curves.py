# -*- coding: utf-8 -*-
"""把 500M 两条腿 + 新 336M 的 loss / val 曲线画成一张图（替代"开终端截屏"）。

为什么画图而不是截终端：日志是 JSONL（每 20 步一行），终端里只能看到尾巴；
画出来才能同时看**三条腿的相对位置**、**有没有 spike**、**val 有没有在往下走**。
三条腿的 loss **不能横向比绝对值**（词表 65k 与语料不同）——只有各自的趋势有意义。

用法：
    python ops/plot_curves.py --out docs/gpu-training/训练曲线-500M-N336.png
"""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

#: Windows 自带中文字体：不设这个，标题里的中文会变成方框（DejaVu Sans 没有 CJK 字形）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np  # noqa: E402

SRC = pathlib.Path(r"D:\my_projects\_dsh_gpu")
#: 优先用**仓库里拉回来的日志**（`python ops/fetch_logs.py` 更新），
#: 缺失时才退回本机缓存目录 —— 这样"画图"不依赖某个临时目录还在不在。
REPO_LOGS = pathlib.Path(__file__).resolve().parent.parent / "docs" / "gpu-training" / "logs"
ARMS = [("M500  (modern+Muon, 500M)", "M500/M500.jsonl", "#1f77b4"),
        ("M500L (legacy+AdamW, 509M)", "M500L/M500L.jsonl", "#ff7f0e"),
        ("N336  (modern+Muon, 336M, 含代码)", "N336/N336.jsonl", "#2ca02c")]


def find_log(rel: str) -> pathlib.Path:
    for root in (REPO_LOGS, SRC):
        p = root / rel
        if p.is_file():
            return p
        p2 = root / pathlib.Path(rel).name
        if p2.is_file():
            return p2
    return REPO_LOGS / rel


def load(p: pathlib.Path) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float]]]:
    steps, losses, vals = [], [], []
    if not p.is_file():
        return np.array(steps), np.array(losses), vals
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if "loss" in d:
            steps.append(d["step"])
            losses.append(d["loss"])
        if "val_mean" in d:
            vals.append((d["step"], d["val_mean"]))
    return np.array(steps), np.array(losses), vals


def smooth(y: np.ndarray, k: int = 25) -> np.ndarray:
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    for i, (label, fn, color) in enumerate(ARMS):
        st, ls, vals = load(find_log(fn))
        ax = axes[0] if i < 2 else axes[1]
        if len(st):
            ax.plot(st, ls, alpha=0.18, color=color, linewidth=0.6)
            sm = smooth(ls)
            ax.plot(st[len(st) - len(sm):] if len(sm) != len(st) else st, sm,
                    color=color, linewidth=1.8, label=f"{label} · {len(st)} 点")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, loc="upper right")
    #: 标题在循环**外面**设：两条 500M 腿共用左图，写在循环里会被第二条覆盖成错的
    axes[0].set_title("train loss · 500M 两条腿（淡线=原始，粗线=滑动平均 25）")
    axes[1].set_title("train loss · N336（新 336M，刚起跑）")
    for ax in axes[:2]:
        ax.set_xlabel("step")
        ax.set_ylabel("loss (nat / token)")

    #: val：三条腿都放（N336 有 eval，200 批）
    ax = axes[2]
    for label, fn, color in ARMS:
        _st, _ls, vals = load(find_log(fn))
        if vals:
            xs, ys = zip(*vals)
            ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.4, color=color,
                    label=label.split("（")[0].split("(")[0].strip())
    ax.set_title("val_mean（越低越好；**不同词表/语料不可横向比**）")
    ax.set_xlabel("step")
    ax.set_ylabel("val_mean (nat / token)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("")
    fig.tight_layout()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"→ {out} ({out.stat().st_size/1024:.0f} KB)")

    for label, fn, _c in ARMS:
        st, ls, vals = load(find_log(fn))
        if len(st):
            print(f"{label:34s} step {int(st[-1]):>7d} · loss 首 {ls[0]:.3f} → 末 {ls[-1]:.3f} "
                  f"· 最小 {ls.min():.3f}"
                  + (f" · val 末 {vals[-1][1]:.4f}（best {min(v for _, v in vals):.4f}）" if vals else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
