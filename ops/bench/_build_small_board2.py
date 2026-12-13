# -*- coding: utf-8 -*-
"""610 小模型榜（≤2B，语义尺）：总分 + 事实错误率（简洁版）。"""
from __future__ import annotations
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parents[2]
for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if pathlib.Path(f).exists():
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

rows = json.loads((ROOT / "docs/bench/board610_small.json").read_text(encoding="utf-8"))
rows.sort(key=lambda r: -(r.get("total") or 0))
names = [r["model"] for r in rows][::-1]
totals = [r.get("total") or 0 for r in rows][::-1]
facts = [r.get("fact_rate") for r in rows][::-1]
colors = ["#c0392b" if r.get("ours") else "#7f8c8d" for r in rows][::-1]

fig, ax = plt.subplots(figsize=(10, 4.6), dpi=160)
bars = ax.barh(names, totals, color=colors)
for b, t, f in zip(bars, totals, facts):
    label = f"{t} 分" + (f" · 事实错误 {f}%" if f else " · 事实错误 待测")
    ax.text(b.get_width() + 4, b.get_y() + b.get_height() / 2, label, va="center", fontsize=8.5)
ax.set_xlim(0, 520)
ax.set_xlabel("610 语义分（≤2B；红=自研，灰=外部开源）")
ax.set_title("610 小模型榜（≤2B，语义尺；事实错误率见标注）", fontsize=11.5)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
out = ROOT / "docs/bench/board610_small.png"
fig.savefig(out)
print("saved", out)
