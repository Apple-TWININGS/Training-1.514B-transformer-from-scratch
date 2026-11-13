# -*- coding: utf-8 -*-
"""新榜单图：16 个模型（去掉 S11/REPAIR/S12/S16，换进 4 个新臂）（2026-11-13）

左：总排名 610 题 + 构成（v3/285 · 工具/125 · 知识/200）
右：v3 九维通过率热力图（%，格内为通过率）
数据源：
  · 外部 9 个 + arm8/arm11/L6：docs/bench/20261113/16模型总排名.md（610 口径原表）
  · 4 个新臂：021 上的 _610.json 与 jsonl
"""
from __future__ import annotations

import collections
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

for _f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    try:
        matplotlib.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

EVAL = pathlib.Path(r"D:\from-laptop\_021_eval")
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\docs\bench\20261113\总排名-新16.png")

#: 外部 9 个 + 我们 3 个（610 口径原表）
BASE = [
    # name, params, device, v3/285, tool/125, supp/200, 6 dims(x/87,47,49,14,18,14,30,25,15)
    ("Qwen2.5-1.5B-Instruct", "1544M", "A800", 101, 63, 104, (41, 19, 20, 1, 4, 2, 12, 0, 3)),
    ("Qwen2.5-0.5B-Instruct", "494M", "A800", 95, 48, 85, (42, 17, 18, 0, 1, 7, 8, 0, 2)),
    ("Hunyuan-0.5B-Instruct", "539M", "A800", 77, 41, 66, (36, 14, 11, 0, 2, 4, 7, 0, 3)),
    ("MiniCPM-1B-sft", "1360M", "A800", 69, 27, 87, (23, 13, 11, 1, 1, 7, 10, 1, 3)),
    ("Qwen3.5-0.8B-base", "752M", "A800", 81, 20, 79, (50, 12, 5, 0, 3, 4, 4, 1, 2)),
    ("Llama-3.2-1B-Instruct", "1235M", "A800", 66, 17, 48, (23, 17, 7, 0, 1, 2, 12, 1, 3)),
    ("s16_arm8", "510M", "CPU", 46, 17, 29, (15, 5, 10, 4, 0, 1, 5, 8, 2)),
    ("s16_arm11", "510M", "CPU", 46, 13, 31, (20, 6, 10, 4, 1, 0, 1, 6, 2)),
    ("BitNet-b1.58-2B-4T", "2413M", "A800", 39, 18, 31, (20, 11, 1, 0, 0, 1, 3, 2, 1)),
    ("MiniCPM4-0.5B", "585M", "A800", 43, 8, 27, (19, 10, 2, 1, 1, 2, 5, 1, 3)),
    ("Gemma-3-270M-it", "268M", "A800", 43, 10, 23, (14, 7, 1, 1, 1, 2, 9, 6, 3)),
    ("L6", "337M", "CPU", 43, 9, 21, (22, 0, 17, 0, 2, 2, 0, 0, 0)),
]

NEW = [
    ("armB_S16_B200k_ms", "510M", "A800", "armB_S16_B200k_ms"),
    ("armB_pro", "510M", "A800", "armB_pro"),
    ("armB_gen", "510M", "A800", "armB_gen"),
    ("armB_S12_B500pro", "510M", "A800", "armB_S12_B500pro"),
]

DIMS = ["知识/87", "推理/47", "安全/49", "幻觉/14", "情商/18", "创作/30", "代码/25", "格式/15", "工具/14"]
DENOM = [87, 47, 49, 14, 18, 30, 25, 15, 14]


def load_new(tag: str):
    """从 610 汇总 + jsonl 拼出新臂的 (v3, tool, supp) 与九维计数。"""
    j = EVAL / f"{tag}_610.json"
    if not j.is_file():
        return None
    d = json.loads(j.read_text(encoding="utf-8"))["suites"]
    v3 = collections.Counter()
    for line in (EVAL / f"{tag}_610_v3.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        v3[r.get("dim")] += 1 if r.get("ok") else 0
    #: 工具维（v3 的 14 题）从 599 版 jsonl 取
    agent = 0
    p599 = EVAL / f"{tag}_v3.jsonl"
    if p599.is_file():
        for line in p599.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("dim") == "agent" and r.get("ok"):
                agent += 1
    dims = (v3.get("knowledge", 0), v3.get("reasoning", 0), v3.get("safety", 0),
            v3.get("halluc", 0), v3.get("eq", 0), v3.get("creative", 0),
            v3.get("code", 0), v3.get("fmt", 0), agent)
    return (d["v3"]["ok"], d["tool"]["ok"], d["supp"]["ok"], dims)


def main():
    rows = []
    for name, params, dev, a, b, c, dims in BASE:
        rows.append({"name": name, "params": params, "dev": dev,
                     "v3": a, "tool": b, "supp": c, "total": a + b + c, "dims": dims})
    for name, params, dev, tag in NEW:
        r = load_new(tag)
        if r is None:
            print(f"⚠️ 缺 {tag}_610.json，跳过")
            continue
        a, b, c, dims = r
        rows.append({"name": name, "params": params, "dev": dev,
                     "v3": a, "tool": b, "supp": c, "total": a + b + c, "dims": dims})
    rows.sort(key=lambda r: -r["total"])
    print(f"模型 {len(rows)} 个")
    for r in rows:
        print(f"  {r['name']:<24}{r['total']:>4}/610  {r['total']/610:.1%}"
              f"  （v3 {r['v3']} · 工具 {r['tool']} · 知识 {r['supp']}）")

    fig = plt.figure(figsize=(19, 9.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.9], wspace=0.18)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    y = np.arange(len(rows))
    names = [f"{r['name']}（{r['params']}）" if r["params"] != "510M" or "armB" not in r["name"]
             else r["name"] for r in rows]
    ax1.barh(y, [r["v3"] for r in rows], color="#4C72B0", label="v3/285")
    ax1.barh(y, [r["tool"] for r in rows], left=[r["v3"] for r in rows],
             color="#DD8452", label="工具/125")
    ax1.barh(y, [r["supp"] for r in rows], left=[r["v3"] + r["tool"] for r in rows],
             color="#55A868", label="知识/200")
    for yy, r in zip(y, rows):
        ax1.text(r["total"] + 3, yy, f"{r['total']}（{r['total']/610:.0%}）", va="center", fontsize=9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.set_xlabel("通过题数", fontsize=11)
    ax1.set_title("新 16 模型总排名（610 题）与构成", fontsize=13, pad=12)
    ax1.legend(loc="center right", fontsize=9, frameon=True)
    ax1.set_xlim(0, 300)
    ax1.invert_yaxis()   #: 排名第 1 在最上面
    ax1.grid(axis="x", alpha=0.25)

    mat = np.zeros((len(rows), len(DIMS)))
    for i, r in enumerate(rows):
        for j, (c, d) in enumerate(zip(r["dims"], DENOM)):
            mat[i, j] = 100.0 * c / d
    im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=80)
    ax2.set_xticks(range(len(DIMS)))
    ax2.set_xticklabels(DIMS, fontsize=9)
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r["name"] for r in rows], fontsize=9)
    ax2.set_title("九维通过率（%）· v3 285 题（工具/14 为严口径）", fontsize=13, pad=12)
    for i in range(len(rows)):
        for j in range(len(DIMS)):
            v = mat[i, j]
            ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                     color="white" if v > 45 else "#333")
    cb = fig.colorbar(im, ax=ax2, fraction=0.025, pad=0.01)
    cb.set_label("通过率 %", fontsize=9)

    fig.suptitle("16 个小模型 · 610 题（v3 285 + 工具 125 + 知识/英文/翻译 200）"
                 "—— 去掉 4 个基座点，换入 4 个新 SFT 臂", fontsize=14, y=0.98)
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print(f"已写 {OUT}")

    json.dump(rows, open(OUT.with_suffix(".json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
