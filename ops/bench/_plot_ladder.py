# -*- coding: utf-8 -*-
"""SFT 阶梯（大字版）：左边 610 分 + 基座/数据；中间 12 项**题数**（分母在表头）；右边归因与改进。
   字体整体放大，底部加噪声与空间注释。
"""
import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

DIMS = [("knowledge", "知识", 87), ("reasoning", "推理", 47), ("safety", "安全", 49),
        ("halluc", "幻觉", 14), ("eq", "共情", 18), ("creative", "创作", 30),
        ("code", "代码", 25), ("fmt", "格式", 15), ("english", "英语", 30),
        ("translation", "翻译", 30), ("agent", "工具", 125), ("domain", "领域", 140)]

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
WHY = {
    "v1": "早批数据全是知识问答", "v2": "条数更多，类型没变", "v3": "清洗后知识密度略升",
    "v4": "5 遍充分拟合 + 英语块权重高", "v4plus": "v4 打补丁，混入闲聊噪声", "v5": "换清洗版，条数多但被稀释",
    "v6": "66.8% 新基座首测，数据没换", "v6b": "换配比但只跑 1 遍", "v6d": "干净集 254k，eq 加码、代码被裁",
    "v6d_50": "50% 基座 + v6d 数据", "v7b": "74.8% 基座 + 307k",
    "v8.3": "eq_safety 大幅加码", "v8.3+补课": "只补了工具专项", "v8.4(60%)": "60% 基座 + 28 万新数据",
    "v8.8(60%)": "继续 60% 基座，只 1 遍", "v8.9": "80% 基座 + 词表/文书块",
    "v8.10": "英语块权重最高 + 补课", "v8.12": "域名/场景块扩充，工具被挤掉",
    "v8.13": "领域+技术+代码+COT，缺寒暄", "v8.14": "领域/技术/工具齐加，3 遍",
    "v8.15": "寒暄+百科实体，2 遍",
}
NEXT = {
    "v1": "补格式/抗幻觉", "v2": "加对话/工具", "v3": "补创作", "v4": "补抗幻觉",
    "v4plus": "剔闲聊噪声", "v5": "回到 v4 配比", "v6": "沿用 v4 数据", "v6b": "跑满 3 遍",
    "v6d": "恢复代码块", "v6d_50": "换 80% 基座", "v7b": "补代码/格式",
    "v8.3": "安全块换讲理式", "v8.3+补课": "按维度均衡补", "v8.4(60%)": "升基座",
    "v8.8(60%)": "升基座 + 多遍", "v8.9": "降 HTML、升 code_exec",
    "v8.10": "工具 +5k", "v8.12": "补工具专项", "v8.13": "补寒暄/百科",
    "v8.14": "英语 ×2", "v8.15": "补书信/创作",
}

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

FS = 12.6          # 基础字号（比原来大约 3 号）
fig = plt.figure(figsize=(27, 0.62 * n + 3.0), dpi=115)

ax = fig.add_axes([0.115, 0.075, 0.13, 0.80])
y = np.arange(n)[::-1]
ax.barh(y, vals, color=["#1f4e79" if v == best else "#a9cce3" for v in vals], height=0.66)
for yi, v in zip(y, vals):
    ax.text(v + 2, yi, str(v), va="center", fontsize=FS - 1)
ax.set_yticks(y)
ax.set_yticklabels([f"{nm}  {SPEC.get(nm, ('?','?'))[0]} / {SPEC.get(nm, ('?','?'))[1]}"
                    for nm in names], fontsize=FS - 1.2)
ax.set_xlim(0, best * 1.18)
ax.set_title("610 分", fontsize=FS, loc="left", pad=8)
ax.grid(axis="x", alpha=0.25)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", labelsize=FS - 2)

gx = fig.add_axes([0.275, 0.075, 0.40, 0.80])
gx.set_xlim(0, len(DIMS))
gx.set_ylim(-0.6, n + 0.4)
gx.axis("off")
for j, (k, cn, den) in enumerate(DIMS):
    gx.text(j + 0.5, n + 0.02, cn, ha="center", fontsize=FS - 0.6, fontweight="bold")
    gx.text(j + 0.5, n - 0.40, f"共 {den} 题", ha="center", fontsize=FS - 2.4, color="#777")
for i, nm in enumerate(names):
    yi = y[i]
    d = suites.get(REV.get(nm, ""), {})
    for j, (k, cn, den) in enumerate(DIMS):
        ov = (d.get("dims") or {}).get(k)
        if not ov or not ov[1]:
            gx.text(j + 0.5, yi, "—", ha="center", va="center", fontsize=FS - 1.6, color="#bbb")
            continue
        got, tot = ov[0], ov[1]
        rate = got / tot
        color = plt.cm.RdYlGn(min(1.0, max(0.0, rate / 0.75)))
        gx.add_patch(Rectangle((j + 0.04, yi - 0.36), 0.92, 0.72, facecolor=color, alpha=0.55, lw=0))
        gx.text(j + 0.5, yi, f"{got}", ha="center", va="center", fontsize=FS - 1.2,
                color="#123" if rate > 0.25 else "#333")

tx = fig.add_axes([0.685, 0.075, 0.305, 0.80])
tx.set_xlim(0, 1)
tx.set_ylim(-0.6, n + 0.4)
tx.axis("off")
tx.text(0.0, n + 0.02, "为什么是这个分", fontsize=FS - 0.6, fontweight="bold")
tx.text(0.64, n + 0.02, "改进思路", fontsize=FS - 0.6, fontweight="bold", color="#1f4e79")
for i, nm in enumerate(names):
    yi = y[i]
    tx.text(0.0, yi, WHY.get(nm, "—"), fontsize=FS - 1.6, va="center", color="#333")
    tx.text(0.64, yi, NEXT.get(nm, ""), fontsize=FS - 1.6, va="center", color="#1f4e79")
    if i % 2 == 0:
        tx.add_patch(Rectangle((0, yi - 0.5), 1, 1, facecolor="#f5f8fb", lw=0, zorder=0))

fig.suptitle("SFT 版本阶梯 · 基座 / 数据量 / 12 项通过题数 / 归因与改进（2026-11-23 修订答案键）",
             fontsize=FS + 3, x=0.115, ha="left", y=0.985)
fig.text(0.115, 0.018,
         "注：12 项全部是「通过题数」，分母见表头；610 全卷的 95% 波动约 ±20 分，2 分之差不构成证据。"
         "安全维度历史上限 43%（v7b 21/49），v8.15 现为 35%（17/49），约 4 题空间。",
         fontsize=FS - 1.4, color="#555")
fig.savefig("sft_ladder.png")
print("→ sft_ladder.png（大字版，题数口径）")
