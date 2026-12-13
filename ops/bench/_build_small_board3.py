# -*- coding: utf-8 -*-
"""610 小模型榜（≤2B，语义尺，全量已测臂）——2026-12-13。

统一语义尺；我方臂用 12/12–12/13 同日评测值，外部模型用 12/10 同尺值。
标注事实错误率（knowledge+domain 事实闸）。
"""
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

rows = [
    ("Qwen2.5-1.5B-Instruct", 430, 16.7, False),
    ("Puro-2B-OSS-SFT", 414, 19.6, True),
    ("MiniCPM5-1B", 340, None, False),
    ("OSS-1.5B-v6", 340, None, True),
    ("OSS-1.5B-ctV3", 338, 44.1, True),
    ("OSS-1.5B-mixv5", 327, 41.0, True),
    ("OSS-1.5B-V3@223k", 322, 47.8, True),
    ("OSS-1.5B-combo@223k", 320, 43.8, True),
    ("OSS-1.5B-mixv4@223k", 315, 46.0, True),
    ("OSS-1.5B-V5", 295, None, True),
    ("R1-Distill-1.5B", 241, None, False),
    ("OSS-1.5B-code1h", 237, None, True),
    ("Llama-3.2-1B", 217, None, False),
    ("Hunyuan-0.5B", 196, None, False),
]
rows.sort(key=lambda r: -r[1])
names = [r[0] for r in rows][::-1]
totals = [r[1] for r in rows][::-1]
facts = [r[2] for r in rows][::-1]
colors = ["#c0392b" if r[3] else "#7f8c8d" for r in rows][::-1]

fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=160)
bars = ax.barh(names, totals, color=colors)
for b, t, f in zip(bars, totals, facts):
    label = f"{t} 分" + (f" · 事实错误 {f}%" if f else " · 事实错误 待测")
    ax.text(b.get_width() + 4, b.get_y() + b.get_height() / 2, label, va="center", fontsize=8)
ax.set_xlim(0, 520)
ax.set_xlabel("610 语义分（≤2B；红=自研，灰=外部开源）")
ax.set_title("610 小模型榜（≤2B，统一语义尺，2026-12-13）", fontsize=11.5)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
out = ROOT / "docs/bench/board610_small.png"
fig.savefig(out)

data = [{"model": n, "params": "", "total": t, "fact_rate": f, "ours": o,
         "rate": round(100 * t / 610, 1), "n": 610}
        for n, t, f, o in sorted(rows, key=lambda r: -r[1])]
(ROOT / "docs/bench/board610_small.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", out, len(rows), "rows")
