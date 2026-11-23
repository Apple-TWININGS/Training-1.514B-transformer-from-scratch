# -*- coding: utf-8 -*-
"""SFT 阶梯：列距收紧 + 增加「相对上一版」差值列。"""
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
DATA = {
    "v1": "194k 知识问答（无对话/格式/幻觉样本 → 格式 2/15、幻觉 1/14）",
    "v2": "213k 知识问答（同上，只加条数 → 知识 43/87、格式 2/15）",
    "v3": "190k 清洗版知识（密度略升 → 知识 43/87，格式仍 2/15）",
    "v4": "190k×5 遍共 23,736 步（english 4.3k×5 → 英语 24/30、共情 10/18）",
    "v4plus": "v4 数据 + LCCC 闲聊补丁（闲聊噪声 → 格式 3/15、英语 15/30）",
    "v5": "221k 清洗版（条数多、强项被稀释 → 英语 15/30、共情 14/18）",
    "v6": "66.8% 基座沿用 v5 数据 1 遍（欠拟合 → 知识 31/87）",
    "v6b": "66.8% 基座换配比 1 遍（同欠拟合 → 共情 12/18）",
    "v6d": "254k 干净集 + eq_safety 加码（eq 15/18，代码块被裁 → 5/25）",
    "v6d_50": "254k 干净集 + 50% 基座（基座弱 → 知识 40/87 封顶）",
    "v7b": "307k + 74.8% 基座（无代码/格式块 → 代码 3/25、格式 5/15）",
    "v8.3": "268k + eq_safety 大加码（共情 17/18=94%，安全块窄 → 5/49）",
    "v8.3+补课": "268k + 工具补课 14k（工具 57/125=46%，其余维度没动）",
    "v8.4(60%)": "280k + 60% 基座（基座拖累 → 知识 43/87、安全 7/49）",
    "v8.8(60%)": "275k + 文书块 + 60% 基座 1 遍（→ 共情 12/18、创作 11/30）",
    "v8.9": "294k 词表/文书块（HTML 挤掉 code_exec → 代码 3/25）",
    "v8.10": "281k，english 4.3k 权重最高（英语 25/30，工具仅 28/125）",
    "v8.12": "300k + 域名/场景块（知识 43/87，工具掉到 19/125）",
    "v8.13": "268k：领域+技术+代码+COT+工具（缺寒暄/百科 → 共情 10/18）",
    "v8.14": "323k×3：领域 12k+技术 21k+代码 24k+LeetCode 294（工具 40/125）",
    "v8.15": "330k×2：说话 1,330+百科 660+日常 636+K12 6,135（知识 44/87、工具 45/125）",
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


ORDER = ["v4", "v4plus", "v5", "v6", "v6b", "v6d", "v6d_50", "v7b",
         "v8.3", "v8.3+补课", "v8.4(60%)", "v8.8(60%)", "v8.9", "v8.10",
         "v8.12", "v8.13", "v8.14", "v8.15"]
by_version = [n for n in ORDER if n in rows]
delta = {}
prev = None
for nm in by_version:
    cur = int(rows[nm]["total"])
    if prev is not None:
        delta[nm] = cur - int(rows[prev]["total"])
    prev = nm

names = sorted(by_version, key=lambda n: -int(rows[n]["total"]))
vals = [int(rows[n]["total"]) for n in names]
best = max(vals)
n = len(names)

FS = 18.5
fig = plt.figure(figsize=(38, 1.02 * n + 3.6), dpi=105)

ax = fig.add_axes([0.083, 0.07, 0.095, 0.79])
y = np.arange(n)[::-1]
ax.barh(y, vals, color=["#1f4e79" if v == best else "#a9cce3" for v in vals], height=0.60)
for yi, v in zip(y, vals):
    ax.text(v + 2, yi, str(v), va="center", fontsize=FS - 1,
            fontweight="bold" if v == best else "normal")
ax.set_yticks(y)
ax.set_yticklabels([f"{nm}  {SPEC.get(nm, ('?','?'))[0]} / {SPEC.get(nm, ('?','?'))[1]}"
                    for nm in names], fontsize=FS - 3.6, fontweight="bold")
ax.set_xlim(0, best * 1.24)
ax.set_title("610 分", fontsize=FS, loc="left", pad=8, fontweight="bold")
ax.grid(axis="x", alpha=0.25)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", labelsize=FS - 4)

gx = fig.add_axes([0.185, 0.07, 0.278, 0.79])
gx.set_xlim(0, len(DIMS))
gx.set_ylim(-0.6, n + 0.5)
gx.axis("off")
for j, (k, cn, den) in enumerate(DIMS):
    gx.text(j + 0.5, n + 0.04, cn, ha="center", fontsize=FS - 3.4, fontweight="bold")
    gx.text(j + 0.5, n - 0.44, f"/{den}", ha="center", fontsize=FS - 6.4, color="#666")
for i, nm in enumerate(names):
    yi = y[i]
    d = suites.get(REV.get(nm, ""), {})
    for j, (k, cn, den) in enumerate(DIMS):
        ov = (d.get("dims") or {}).get(k)
        if not ov or not ov[1]:
            gx.text(j + 0.5, yi, "—", ha="center", va="center", fontsize=FS - 4.4, color="#bbb")
            continue
        got, tot = ov[0], ov[1]
        rate = got / tot
        color = plt.cm.RdYlGn(min(1.0, max(0.0, rate / 0.75)))
        gx.add_patch(Rectangle((j + 0.04, yi - 0.42), 0.92, 0.84, facecolor=color, alpha=0.55, lw=0))
        gx.text(j + 0.5, yi, f"{got}", ha="center", va="center", fontsize=FS - 4.2,
                fontweight="bold" if rate >= 0.6 else "normal",
                color="#123" if rate > 0.25 else "#333")

# 数据列（紧接小分）
tx = fig.add_axes([0.470, 0.07, 0.300, 0.79])
tx.set_xlim(0, 1)
tx.set_ylim(-0.6, n + 0.5)
tx.axis("off")
tx.text(0.0, n + 0.04, "数据里有什么（括号内 = 对应维度的分）", fontsize=FS - 3.2, fontweight="bold")
for i, nm in enumerate(names):
    yi = y[i]
    bold = nm == "v8.15"
    if bold:
        tx.add_patch(Rectangle((0, yi - 0.5), 1, 1.0, facecolor="#eaf3fb", lw=0, zorder=0))
    tx.text(0.0, yi, DATA.get(nm, "—"), fontsize=FS - 3.2, va="center",
            fontweight="bold" if bold else "normal", color="#222")

# Δ 列
dx = fig.add_axes([0.772, 0.07, 0.045, 0.79])
dx.set_xlim(0, 1)
dx.set_ylim(-0.6, n + 0.5)
dx.axis("off")
dx.text(0.0, n + 0.04, "Δ 较上一版", fontsize=FS - 3.6, fontweight="bold", color="#7d3c98")
for i, nm in enumerate(names):
    yi = y[i]
    dv = delta.get(nm)
    if dv is None:
        continue
    color = "#1e6b34" if dv > 0 else ("#c0392b" if dv < 0 else "#777")
    dx.text(0.06, yi, f"{dv:+d}" if dv else "0", fontsize=FS - 3.6, va="center",
            color=color, fontweight="bold" if abs(dv) >= 5 else "normal")

# 改进思路（紧贴 Δ）
nx = fig.add_axes([0.820, 0.07, 0.175, 0.79])
nx.set_xlim(0, 1)
nx.set_ylim(-0.6, n + 0.5)
nx.axis("off")
nx.text(0.0, n + 0.04, "改进思路", fontsize=FS - 3.2, fontweight="bold", color="#1f4e79")
for i, nm in enumerate(names):
    yi = y[i]
    bold = nm == "v8.15"
    if bold:
        nx.add_patch(Rectangle((0, yi - 0.5), 1, 1.0, facecolor="#eaf3fb", lw=0, zorder=0))
    nx.text(0.0, yi, NEXT.get(nm, ""), fontsize=FS - 3.2, va="center", color="#1f4e79",
            fontweight="bold" if bold else "normal")

fig.suptitle("SFT 版本阶梯 · 基座 / 数据量 / 12 项通过题数 / 数据构成 / 相对上一版差值 / 改进（2026-11-23 修订答案键）",
             fontsize=FS + 3, x=0.083, ha="left", y=0.992, fontweight="bold")
fig.text(0.083, 0.012,
         "注：12 项为「通过题数」，分母见表头；红字 = 该分偏低的主因。Δ = 相对版本序上的上一版；"
         "610 全卷 95% 波动约 ±20 分，±2 分不构成证据。安全维度上限 43%（v7b 21/49），v8.15 现 35%（17/49），约 4 题空间。",
         fontsize=FS - 3.4, color="#444")
fig.savefig("sft_ladder.png")
print("→ sft_ladder.png（收紧列距 + Δ 列）")
