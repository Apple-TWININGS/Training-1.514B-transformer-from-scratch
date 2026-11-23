# -*- coding: utf-8 -*-
"""SFT 阶梯（合并版）：左边横向柱状（610 分 + 基座 + 数据量），右边各臂强项/弱项。"""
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
REV = {"v4": "sft_v4", "v5": "sft_v5", "v4plus": "v4plus", "v6d": "v6d", "v7b": "v7b",
       "v6": "v6", "v6b": "v6b", "v6d_50": "v6d_50", "v8.3": "v83", "v8.3+补课": "v83patch",
       "v8.4(60%)": "v84_60p", "v8.8(60%)": "v88_60p", "v8.9": "v89", "v8.10": "v810",
       "v8.12": "v812", "v8.13": "v813", "v8.14": "v814", "v8.15": "v815"}

B = json.loads(pathlib.Path(r"docs\bench\board610.json").read_text(encoding="utf-8"))
rows = {r["model"]: r for r in B["rows"]}
suites = {d["name"]: d for d in json.loads(
    pathlib.Path(r"dist\20261123\rescore_suites_1123.json").read_text(encoding="utf-8"))}


def key(name):
    m = re.match(r"v(\d+)(?:\.(\d+))?", name)
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (99, 0)


names = sorted([n for n in rows if re.match(r"^v\d", n)], key=lambda n: -int(rows[n]["total"]))
vals = [int(rows[n]["total"]) for n in names]
best = max(vals)
n = len(names)

fig = plt.figure(figsize=(15.5, 0.44 * n + 1.8), dpi=130)
ax = fig.add_axes([0.20, 0.06, 0.30, 0.84])
y = np.arange(n)[::-1]
colors = ["#1f4e79" if v == best else "#a9cce3" for v in vals]
ax.barh(y, vals, color=colors, height=0.66)
for yi, v, nm in zip(y, vals, names):
    ax.text(v + 2, yi, str(v), va="center", fontsize=8.6,
            fontweight="bold" if v == best else "normal")
ax.set_yticks(y)
ax.set_yticklabels([f"{nm}   {SPEC.get(nm, ('?', '?'))[0]} / {SPEC.get(nm, ('?', '?'))[1]}"
                    for nm in names], fontsize=8.4)
ax.set_xlim(0, best * 1.14)
ax.set_xlabel("610 分")
ax.set_title("SFT 版本阶梯 · 基座 / 数据量 / 强项 / 弱项（2026-11-23 修订答案键）",
             fontsize=11.5, loc="left", pad=10)
ax.grid(axis="x", alpha=0.25)
ax.tick_params(axis="y", length=0)

tx = fig.add_axes([0.545, 0.06, 0.435, 0.84])
tx.axis("off")
tx.set_xlim(0, 1)
tx.set_ylim(-0.5, n - 0.5)
for yi in y:
    tx.axhline(yi + 0.5, color="#e6ecf2", lw=0.8)
for i, nm in enumerate(names):
    yi = y[i]
    d = suites.get(REV.get(nm, ""), {})
    dims = {k: v for k, v in (d.get("dims") or {}).items() if k in DIMCN and v[1] >= 10}
    if dims:
        rate = {k: v[0] / v[1] for k, v in dims.items()}
        good = sorted(rate, key=lambda k: -rate[k])[:2]
        bad = sorted(rate, key=lambda k: rate[k])[:2]
        g_txt = "、".join(f"{DIMCN[k]} {rate[k]:.0%}" for k in good)
        b_txt = "、".join(f"{DIMCN[k]} {rate[k]:.0%}" for k in bad)
    else:
        g_txt = b_txt = "—"
    tx.text(0.00, yi, "强项", fontsize=8.2, color="#1e6b34", va="center", fontweight="bold")
    tx.text(0.09, yi, g_txt, fontsize=8.4, va="center", color="#1e6b34")
    tx.text(0.50, yi, "弱项", fontsize=8.2, color="#a33", va="center", fontweight="bold")
    tx.text(0.59, yi, b_txt, fontsize=8.4, va="center", color="#a33")
tx.text(0.00, n - 0.35, "（右列 = 该臂自己 12 项维度里最强 / 最弱的两项）", fontsize=8.6, color="#777")

fig.savefig("sft_ladder.png")
print("→ sft_ladder.png（合并版）", "行数", n)
