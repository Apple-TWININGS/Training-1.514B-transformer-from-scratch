import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ---------------- 1) loss ----------------
rows = []
for line in pathlib.Path(r"dist\20261123\log_002.jsonl").open(encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    try:
        d = json.loads(line)
    except Exception:
        continue
    st = int(d.get("step") or 0)
    if st > 160000:
        continue
    rows.append((st, float(d.get("loss") or 0), str(d.get("bucket") or "?")))
rows.sort()
steps = np.array([r[0] for r in rows])
loss = np.array([r[1] for r in rows])
buck = np.array([r[2] for r in rows])
print("点", len(steps), steps.min(), "→", steps.max())


def binned(x, y, width=500):
    edges = np.arange(x.min(), x.max() + width, width)
    idx = np.digitize(x, edges)
    xs, ys, ss = [], [], []
    for i in range(1, len(edges)):
        m = idx == i
        if m.sum() < 3:
            continue
        xs.append(edges[i - 1] + width / 2)
        ys.append(np.median(y[m]))
        ss.append(np.std(y[m]))
    return np.array(xs), np.array(ys), np.array(ss)


fig, ax = plt.subplots(figsize=(12.5, 6.4), dpi=130)
x, y, s = binned(steps, loss, 2500)
ax.fill_between(x, np.maximum(y - s, 0.1), y + s, color="#bcd2e8", alpha=0.45, lw=0, label="±1σ（2500 步窗口）")
ax.plot(x, y, color="#1f4e79", lw=2.2, label="整体趋势（2500 步中位数）")

GROUPS = {
    "zh 中文": ("zh", "#e67e22"),
    "en 英文": ("en", "#2980b9"),
    "code 代码": ("code", "#27ae60"),
    "math 数学": ("math", "#c0392b"),
}
for label, (pref, color) in GROUPS.items():
    m = np.array([b.startswith(pref) for b in buck])
    if m.sum() < 200:
        continue
    xb, yb, sb = binned(steps[m], loss[m], 1500)
    ax.plot(xb, yb, lw=1.5, color=color, alpha=0.9, label=f"{label}（{m.sum()} 条日志）")

ax.axvline(170288, color="#7f8c8d", ls="--", lw=1.1)
ax.annotate("93% 退火点 170,288", xy=(170288, ax.get_ylim()[1] * 0.6),
            xytext=(170288 - 26000, ax.get_ylim()[1] * 0.55),
            fontsize=9, color="#555", arrowprops=dict(arrowstyle="->", color="#888", lw=0.9))
ax.set_xlabel("step")
ax.set_ylabel("loss")
ax.set_yscale("log")
ax.set_title("图 1 · 预训练 loss —— 1.5B / 2×A800 / 36B token 预算（每 20 步一条日志）", fontsize=12)
ax.grid(alpha=0.25)
ax.legend(fontsize=9, loc="lower left")
fig.tight_layout()
fig.savefig("training_curve.png")
print("→ training_curve.png")

# ---------------- 2) 吞吐 ----------------
hs, ht = [], []
pat = re.compile(r"step=(\d+)\s+\(([\d.]+)%\).*?tok/s=(\d+)")
for line in pathlib.Path(r"dist\20261123\health_002.log").open(encoding="utf-8"):
    m = pat.search(line)
    if m:
        st = int(m.group(1))
        if st > 160000:
            continue
        hs.append(st); ht.append(int(m.group(3)))
fig, ax = plt.subplots(figsize=(12.5, 4.4), dpi=130)
if hs:
    ax.plot(hs, np.array(ht) / 1000, color="#2e7d32", lw=1.5, marker="o", ms=2.2)
    mean = float(np.mean(ht)) / 1000
    ax.axhline(mean, color="#888", ls=":", lw=1, label=f"均值 {mean:.1f}k tok/s")
    ax.legend(fontsize=9)
ax.set_xlabel("step")
ax.set_ylabel("吞吐（k tok/s，两条卡合计）")
ax.set_title("图 2 · 训练吞吐随时间（健康检查每 20 步采样一次）", fontsize=12)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("training_throughput.png")
print("→ training_throughput.png")

# ---------------- 3) SFT 阶梯 ----------------
B = json.loads(pathlib.Path(r"docs\bench\board610.json").read_text(encoding="utf-8"))
ours = [(r["model"], int(r["total"])) for r in B["rows"]
        if r.get("ours") and re.match(r"^v\d", r["model"])]


def key(name):
    m = re.match(r"v(\d+)(?:\.(\d+))?", name)
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (99, 0)


ours.sort(key=lambda kv: key(kv[0]))
names = [k for k, _ in ours]
vals = [v for _, v in ours]
colors = ["#a9cce3"] * len(vals)
colors[int(np.argmax(vals))] = "#1f4e79"
fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=130)
ax.bar(range(len(vals)), vals, color=colors)
for i, v in enumerate(vals):
    ax.text(i, v + 2, str(v), ha="center", fontsize=8)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8.5)
ax.set_ylabel("610 分")
ax.set_ylim(0, max(vals) * 1.2)
ax.set_title("图 3 · SFT 版本阶梯（610 题，2026-11-23 修订答案键）", fontsize=12)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig("sft_ladder.png")
print("→ sft_ladder.png")
