# -*- coding: utf-8 -*-
"""SFT 阶梯（全量版）：左边 610 分 + 基座/数据；中间 12 项小分；右边「为什么」与「改进」。"""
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

# 为什么 + 改进（各一句，按已知事实）
NOTE = {
    "v15/1": ("", ""),
}
WHY = {
    "v1": ("早批数据以知识问答为主", "补格式/抗幻觉"),
    "v2": ("同上，条数更多但没新类型", "加对话与工具"),
    "v3": ("清洗后知识密度略升", "补创作与格式"),
    "v4": ("5 遍充分拟合，英语块权重高", "格式/抗幻觉仍无数据"),
    "v4plus": ("v4 打补丁，混入闲聊数据", "闲聊噪声拉低格式"),
    "v5": ("换清洗版数据，条数更多", "多样本反而稀释强项"),
    "v6": ("66.8% 新基座首测", "基座换了但数据没变"),
    "v6b": ("换配比但只跑 1 遍", "遍数不足，欠拟合"),
    "v6d": ("干净集 254k，eq 块加码", "代码块被裁掉"),
    "v6d_50": ("50% 基座 + v6d 数据", "基座太弱，知识受限"),
    "v7b": ("74.8% 基座 + 307k", "代码/格式数据缺失"),
    "v8.3": ("eq_safety 大幅加码", "安全块过窄，拒绝模板少"),
    "v8.3+补课": ("补了工具专项", "只补工具，其它维度不动"),
    "v8.4(60%)": ("60% 基座 + 28 万新数据", "基座偏弱"),
    "v8.8(60%)": ("继续 60% 基座", "同上，且只 1 遍"),
    "v8.9": ("80% 基座 + 词表/文书块", "代码被 HTML 块挤掉"),
    "v8.10": ("英语块权重最高 + 补课", "工具与格式仍然薄"),
    "v8.12": ("域名/场景块扩充", "知识涨、工具掉"),
    "v8.13": ("领域+技术+代码+COT", "缺寒暄与实体百科"),
    "v8.14": ("领域/技术/工具三块齐加，3 遍", "英文被中文长答稀释"),
    "v8.15": ("寒暄+百科实体，2 遍", "书信与创作仍弱"),
}
NEXT = {
    "v1": "补格式/抗幻觉", "v2": "加对话/工具", "v3": "补创作", "v4": "补抗幻觉",
    "v4plus": "剔闲聊噪声", "v5": "回到 v4 配比", "v6": "沿用 v4 数据", "v6b": "跑满 3 遍",
    "v6d": "恢复代码块", "v6d_50": "换 80% 基座", "v7b": "补代码/格式",
    "v8.3": "安全块换成讲理式", "v8.3+补课": "按维度均衡补", "v8.4(60%)": "升基座",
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

fig = plt.figure(figsize=(24, 0.52 * n + 2.4), dpi=120)

# --- 左：柱状 ---
ax = fig.add_axes([0.105, 0.07, 0.15, 0.80])
y = np.arange(n)[::-1]
ax.barh(y, vals, color=["#1f4e79" if v == best else "#a9cce3" for v in vals], height=0.66)
for yi, v in zip(y, vals):
    ax.text(v + 2, yi, str(v), va="center", fontsize=9,
            fontweight="bold" if v == best else "normal")
ax.set_yticks(y)
ax.set_yticklabels([f"{nm}  {SPEC.get(nm, ('?','?'))[0]} / {SPEC.get(nm, ('?','?'))[1]}"
                    for nm in names], fontsize=8.6)
ax.set_xlim(0, best * 1.16)

ax.set_title("610 分", fontsize=10, loc="left", pad=6)
ax.grid(axis="x", alpha=0.25)
ax.tick_params(axis="y", length=0)

# --- 中：12 项小分 ---
gx = fig.add_axes([0.285, 0.07, 0.42, 0.80])
gx.set_xlim(0, len(DIMS))
gx.set_ylim(-0.6, n + 0.35)
gx.axis("off")
for j, (k, cn, den) in enumerate(DIMS):
    gx.text(j + 0.5, n - 0.02, cn, ha="center", fontsize=8.4, fontweight="bold")
    gx.text(j + 0.5, n - 0.44, f"/{den}", ha="center", fontsize=6.8, color="#777")
for i, nm in enumerate(names):
    yi = y[i]
    d = suites.get(REV.get(nm, ""), {})
    for j, (k, cn, den) in enumerate(DIMS):
        ov = (d.get("dims") or {}).get(k)
        if not ov or not ov[1]:
            gx.text(j + 0.5, yi, "—", ha="center", va="center", fontsize=7.6, color="#bbb")
            continue
        rate = ov[0] / ov[1]
        color = plt.cm.RdYlGn(min(1.0, max(0.0, rate / 0.75)))
        gx.add_patch(Rectangle((j + 0.06, yi - 0.36), 0.88, 0.72, facecolor=color, alpha=0.55, lw=0))
        gx.text(j + 0.5, yi, f"{rate*100:.0f}", ha="center", va="center", fontsize=7.8,
                color="#123" if rate > 0.25 else "#333")

# --- 右：归因 + 改进 ---
tx = fig.add_axes([0.715, 0.07, 0.275, 0.80])
tx.set_xlim(0, 1)
tx.set_ylim(-0.6, n + 0.35)
tx.axis("off")
tx.text(0.0, n - 0.02, "为什么是这个分", fontsize=8.6, fontweight="bold")
tx.text(0.62, n - 0.02, "改进思路", fontsize=8.6, fontweight="bold", color="#1f4e79")
for i, nm in enumerate(names):
    yi = y[i]
    why = WHY.get(nm, ("—", ""))[0]
    nxt = NEXT.get(nm, "")
    tx.text(0.0, yi, why, fontsize=8.0, va="center", color="#333")
    tx.text(0.62, yi, nxt, fontsize=8.0, va="center", color="#1f4e79")
    if i % 2 == 0:
        for axx in (tx,):
            axx.add_patch(Rectangle((0, yi - 0.5), 1, 1, facecolor="#f5f8fb", lw=0, zorder=0))

fig.suptitle("SFT 版本阶梯 · 基座 / 数据量 / 12 项小分 / 归因与改进（2026-11-23 修订答案键）", fontsize=13, x=0.105, ha="left", y=0.985)
fig.savefig("sft_ladder.png")
print("→ sft_ladder.png", n, "行 ×", len(DIMS), "维")
