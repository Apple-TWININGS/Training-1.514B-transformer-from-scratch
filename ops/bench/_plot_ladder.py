# -*- coding: utf-8 -*-
"""SFT 阶梯：柱状图带基座/配比备注 + 一张「强项/弱项」表。"""
import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

DIMCN = {"knowledge": "知识", "reasoning": "推理", "safety": "安全", "halluc": "抗幻觉",
         "eq": "共情", "creative": "创作", "code": "代码", "fmt": "格式",
         "english": "英语", "translation": "翻译", "agent": "工具", "domain": "领域"}

# 版本 → (基座, 数据量/遍数)
SPEC = {
    "v1": ("50%", "194k×1"), "v2": ("50%", "213k×1"), "v3": ("50%", "190k×1"),
    "v4": ("56.7%", "190k×5"), "v4plus": ("56.7%", "v4+补丁"), "v5": ("56.7%", "221k×1"),
    "v6": ("≈66.8%", "—"), "v6b": ("≈66.8%", "—"), "v6d": ("66.8%", "254k×1"),
    "v6d_50": ("50%", "254k×1"), "v7b": ("74.8%", "307k×1"),
    "v8.3": ("≈80%", "268k×1"), "v8.3+补课": ("≈80%", "268k+补课"),
    "v8.4(60%)": ("60%", "280k×1"), "v8.8(60%)": ("60%", "275k×1"),
    "v8.9": ("≈80%", "294k×1"), "v8.10": ("≈80%", "281k×1"),
    "v8.12": ("≈80%", "300k×1"), "v8.13": ("≈80%", "268k×1"),
    "v8.14": ("≈80%", "323k×3"), "v8.15": ("≈80%", "330k×2"),
}

B = json.loads(pathlib.Path(r"docs\bench\board610.json").read_text(encoding="utf-8"))
rows = {r["model"]: r for r in B["rows"]}
suites = {d["name"]: d for d in json.loads(
    pathlib.Path(r"dist\20261123\rescore_suites_1123.json").read_text(encoding="utf-8"))}
REV = {"v4": "sft_v4", "v5": "sft_v5", "v4plus": "v4plus", "v6d": "v6d", "v7b": "v7b",
       "v6": "v6", "v6b": "v6b", "v6d_50": "v6d_50", "v8.3": "v83", "v8.3+补课": "v83patch",
       "v8.4(60%)": "v84_60p", "v8.8(60%)": "v88_60p", "v8.9": "v89", "v8.10": "v810",
       "v8.12": "v812", "v8.13": "v813", "v8.14": "v814", "v8.15": "v815"}


def key(name):
    m = re.match(r"v(\d+)(?:\.(\d+))?", name)
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (99, 0)


names = sorted([n for n in rows if re.match(r"^v\d", n)], key=key)
vals = [int(rows[n]["total"]) for n in names]

# ---------- 图 3：柱状 ----------
fig, ax = plt.subplots(figsize=(14, 6.4), dpi=130)
colors = ["#a9cce3"] * len(vals)
colors[int(np.argmax(vals))] = "#1f4e79"
ax.bar(range(len(vals)), vals, color=colors)
for i, v in enumerate(vals):
    ax.text(i, v + 2, str(v), ha="center", fontsize=8.5, fontweight="bold")
labels = []
for n in names:
    base, data = SPEC.get(n, ("?", "?"))
    labels.append(f"{n}\n{base}\n{data}")
ax.set_xticks(range(len(names)))
ax.set_xticklabels(labels, fontsize=7.6)
ax.set_ylabel("610 分")
ax.set_ylim(0, max(vals) * 1.22)
ax.set_title("图 3 · SFT 版本阶梯（610 题，修订答案键）—— 标签第 2 行为基座、第 3 行为数据量×遍数",
             fontsize=12)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig("sft_ladder.png")
print("→ sft_ladder.png")

# ---------- 图 3b：强项/弱项表 ----------
lines = []
for n in names:
    total = int(rows[n]["total"])
    d = suites.get(REV.get(n, ""), {})
    dims = {k: v for k, v in (d.get("dims") or {}).items() if k in DIMCN and v[1] >= 10}
    if not dims:
        lines.append((n, total, "—", "—"))
        continue
    rate = {k: v[0] / v[1] for k, v in dims.items()}
    good = sorted(rate, key=lambda k: -rate[k])[:2]
    bad = sorted(rate, key=lambda k: rate[k])[:2]
    lines.append((n, total,
                  "、".join(f"{DIMCN[k]}{rate[k]:.0%}" for k in good),
                  "、".join(f"{DIMCN[k]}{rate[k]:.0%}" for k in bad)))

fig, ax = plt.subplots(figsize=(11, 8.6), dpi=130)
ax.axis("off")
ax.set_title("图 3b · 各臂的强项与弱项（按该臂 12 项维度通过率排序，2026-11-23 修订答案键）",
             fontsize=12, pad=14)
xs = [0.02, 0.10, 0.24, 0.60]
for x, t in zip(xs, ["版本", "610", "强项（前 2）", "弱项（后 2）"]):
    ax.text(x, 0.955, t, fontsize=10.5, fontweight="bold", transform=ax.transAxes)
y = 0.925
for i, (n, total, good, bad) in enumerate(lines):
    base, data = SPEC.get(n, ("?", "?"))
    ax.text(xs[0], y, n, fontsize=8.6, transform=ax.transAxes,
            fontweight="bold" if total == max(vals) else "normal",
            color="#1f4e79" if total == max(vals) else "black")
    ax.text(xs[1], y, f"{total}  ({base} / {data})", fontsize=8.2, transform=ax.transAxes)
    ax.text(xs[2], y, good, fontsize=8.2, transform=ax.transAxes, color="#1e6b34")
    ax.text(xs[3], y, bad, fontsize=8.2, transform=ax.transAxes, color="#a33")
    y -= 0.0445
fig.tight_layout()
fig.savefig("sft_arm_pros_cons.png")
print("→ sft_arm_pros_cons.png")
for row in lines[:6]:
    print("  ", row)
