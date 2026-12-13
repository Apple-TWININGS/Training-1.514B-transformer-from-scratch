# -*- coding: utf-8 -*-
"""610-long v1 榜（简洁版：总分 + 中位字数）。"""
from __future__ import annotations
import json, pathlib, statistics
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

label = {"v6": "v6（长答重训）", "mixv5": "mixv5", "ctv3": "ctV3（旧最高分）", "t2rbump": "t2r-bump（旧长答臂）"}
res = {}
for k in label:
    p = ROOT / f".cache/longsem_{k}.json"
    if p.exists():
        res[k] = json.loads(p.read_text(encoding="utf-8"))
rows = []
for k, d in res.items():
    lens = []
    fp = ROOT / f".cache/{k}_610long.jsonl"
    if fp.exists():
        for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                lens.append(len(str(json.loads(line).get("text") or "")))
    rows.append((label[k], d.get("sem_total", d["rule_total"]), int(statistics.median(lens)) if lens else 0))
rows.sort(key=lambda r: -r[1])

fig, ax = plt.subplots(figsize=(9.5, 3.8), dpi=160)
names = [r[0] for r in rows][::-1]
totals = [r[1] for r in rows][::-1]
meds = [r[2] for r in rows][::-1]
bars = ax.barh(names, totals, color=["#c0392b" if "v6" in n else "#7f8c8d" for n in names])
for b, t, m in zip(bars, totals, meds):
    ax.text(b.get_width() + 4, b.get_y() + b.get_height() / 2, f"{t} 分 · 中位 {m} 字", va="center", fontsize=9)
ax.set_xlim(0, 240)
ax.set_xlabel("610-long v1（规则 + 语义捞回；共 610 题）")
ax.set_title("610-long v1：结构化长答尺上的四臂对比（2026-12-13）", fontsize=11)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
out = ROOT / "docs/bench/board610_long.png"
fig.savefig(out)
print("saved", out, rows)
