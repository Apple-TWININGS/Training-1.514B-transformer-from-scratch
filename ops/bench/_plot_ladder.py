# -*- coding: utf-8 -*-
"""SFT 阶梯（超大版）：610 分 | 12 项通过题数 | 数据里到底有什么（两行） | 改进"""
import json
import pathlib
import re
import textwrap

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

# 数据里有什么（第一行：主要构成；第二行：导致这个分的关键块）
DATA = {
    "v1": ("百科/知识问答为主，194k 条", "没有对话、格式、抗幻觉样本"),
    "v2": ("知识问答扩到 213k 条", "类型没变，格式/抗幻觉仍为 0"),
    "v3": ("清洗版 190k 条", "知识密度略升，仍无格式块"),
    "v4": ("190k 条跑 5 遍（23,736 步）", "english 4.3k×5 次 → 英语 24/30"),
    "v4plus": ("v4 + 闲聊补丁数据", "LCCC 闲聊混入 → 格式掉到 3/15"),
    "v5": ("清洗版 221k 条，1 遍", "条数多但强项被稀释"),
    "v6": ("66.8% 基座，沿用 v5 数据", "只 1 遍 → 共情/英语都掉"),
    "v6b": ("66.8% 基座，换配比", "只 1 遍，欠拟合"),
    "v6d": ("254k 干净集，eq_safety 加码", "eq 15/18，但代码块被裁到 5/25"),
    "v6d_50": ("254k 干净集，50% 基座", "基座弱 → 知识 40/87 封顶"),
    "v7b": ("307k，74.8% 基座", "无代码/格式/抗幻觉块 → 代码 3/25"),
    "v8.3": ("268k，eq_safety 大加码", "共情 17/18（94%），安全块窄"),
    "v8.3+补课": ("268k + 工具补课 14k", "工具 57/125（46%），其它维度没动"),
    "v8.4(60%)": ("60% 基座 + 280k", "基座弱，数据补不回来"),
    "v8.8(60%)": ("60% 基座 + 275k + 文书块", "仍 1 遍"),
    "v8.9": ("294k，词表/文书块", "HTML 块挤掉 code_exec → 代码 3/25"),
    "v8.10": ("281k，english 4.3k 权重最高", "英语 25/30（83%），工具仅 28/125"),
    "v8.12": ("300k，域名/场景块", "知识涨，工具掉到 19/125"),
    "v8.13": ("268k：领域+技术+代码+COT+工具", "缺寒暄/百科 → 共情 10/18"),
    "v8.14": ("323k×3：领域 12k+技术 21k+代码 24k", "LeetCode 294 + HTML 3k → 工具 40/125"),
    "v8.15": ("330k×2：说话 1,330 + 百科 660 + 日常 636", "+ 心哲 402、人文 528、K12 6,135、wiki 3,000"),
}
NEXT = {
    "v1": "补格式/抗幻觉", "v2": "加对话/工具", "v3": "补创作", "v4": "补抗幻觉",
    "v4plus": "剔闲聊噪声", "v5": "回 v4 配比", "v6": "沿用 v4 数据", "v6b": "跑满 3 遍",
    "v6d": "恢复代码块", "v6d_50": "换 80% 基座", "v7b": "补代码/格式",
    "v8.3": "安全块换讲理式", "v8.3+补课": "按维度均衡补", "v8.4(60%)": "升基座",
    "v8.8(60%)": "升基座+多遍", "v8.9": "降 HTML、升 code_exec", "v8.10": "工具 +5k",
    "v8.12": "补工具专项", "v8.13": "补寒暄/百科", "v8.14": "英语 ×2", "v8.15": "补书信/创作",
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

FS = 15.5          # 更大字号
ROW = 0.95
fig = plt.figure(figsize=(34, ROW * n + 3.6), dpi=105)

ax = fig.add_axes([0.105, 0.07, 0.115, 0.79])
y = np.arange(n)[::-1]
ax.barh(y, vals, color=["#1f4e79" if v == best else "#a9cce3" for v in vals], height=0.62)
for yi, v in zip(y, vals):
    ax.text(v + 2, yi, str(v), va="center", fontsize=FS - 1,
            fontweight="bold" if v == best else "normal")
ax.set_yticks(y)
ax.set_yticklabels([f"{nm}  {SPEC.get(nm, ('?','?'))[0]} / {SPEC.get(nm, ('?','?'))[1]}"
                    for nm in names], fontsize=FS - 2.2,
                   fontweight="bold")
ax.set_xlim(0, best * 1.22)
ax.set_title("610 分", fontsize=FS, loc="left", pad=8, fontweight="bold")
ax.grid(axis="x", alpha=0.25)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", labelsize=FS - 3)

gx = fig.add_axes([0.225, 0.07, 0.335, 0.79])
gx.set_xlim(0, len(DIMS))
gx.set_ylim(-0.6, n + 0.45)
gx.axis("off")
for j, (k, cn, den) in enumerate(DIMS):
    gx.text(j + 0.5, n + 0.02, cn, ha="center", fontsize=FS - 1.4, fontweight="bold")
    gx.text(j + 0.5, n - 0.42, f"/{den}", ha="center", fontsize=FS - 3.2, color="#666")
for i, nm in enumerate(names):
    yi = y[i]
    d = suites.get(REV.get(nm, ""), {})
    for j, (k, cn, den) in enumerate(DIMS):
        ov = (d.get("dims") or {}).get(k)
        if not ov or not ov[1]:
            gx.text(j + 0.5, yi, "—", ha="center", va="center", fontsize=FS - 2.4, color="#bbb")
            continue
        got, tot = ov[0], ov[1]
        rate = got / tot
        color = plt.cm.RdYlGn(min(1.0, max(0.0, rate / 0.75)))
        gx.add_patch(Rectangle((j + 0.04, yi - 0.40), 0.92, 0.80, facecolor=color, alpha=0.55, lw=0))
        gx.text(j + 0.5, yi, f"{got}", ha="center", va="center", fontsize=FS - 2.2,
                fontweight="bold" if rate >= 0.6 else "normal",
                color="#123" if rate > 0.25 else "#333")

tx = fig.add_axes([0.565, 0.07, 0.43, 0.79])
tx.set_xlim(0, 1)
tx.set_ylim(-0.6, n + 0.45)
tx.axis("off")
tx.text(0.0, n + 0.02, "数据里有什么", fontsize=FS - 1, fontweight="bold")
tx.text(0.70, n + 0.02, "改进思路", fontsize=FS - 1, fontweight="bold", color="#1f4e79")
for i, nm in enumerate(names):
    yi = y[i]
    l1, l2 = DATA.get(nm, ("—", ""))
    bold = nm == "v8.15"
    if bold:
        tx.add_patch(Rectangle((0, yi - 0.5), 1, 1.0, facecolor="#eaf3fb", lw=0, zorder=0))
    tx.text(0.0, yi + 0.17, l1, fontsize=FS - 3.4, va="center",
            fontweight="bold" if bold else "normal", color="#222")
    tx.text(0.0, yi - 0.22, l2, fontsize=FS - 3.4, va="center",
            fontweight="bold" if bold else "normal", color="#c0392b")
    tx.text(0.70, yi, NEXT.get(nm, ""), fontsize=FS - 3.0, va="center",
            color="#1f4e79", fontweight="bold" if bold else "normal")
    if i % 2 == 0:
        tx.add_patch(Rectangle((0, yi - 0.5), 1, 1.0, facecolor="#f5f8fb", lw=0, zorder=0))

fig.suptitle("SFT 版本阶梯 · 基座 / 数据量 / 12 项通过题数 / 数据构成 / 改进（2026-11-23 修订答案键）",
             fontsize=FS + 4, x=0.105, ha="left", y=0.99, fontweight="bold")
fig.text(0.105, 0.015,
         "注：12 项为「通过题数」，分母见表头；红色文字 = 该分偏低的主因。610 全卷 95% 波动约 ±20 分，2 分之差不构成证据；"
         "安全维度历史上限 43%（v7b 21/49），v8.15 现 35%（17/49），约 4 题空间。",
         fontsize=FS - 2.6, color="#444")
fig.savefig("sft_ladder.png")
print("→ sft_ladder.png（超大版）")
