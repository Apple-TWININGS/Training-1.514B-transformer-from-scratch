# -*- coding: utf-8 -*-
"""新 16 模型榜（正式版）：基于 total610.json + 4 个新臂的评测结果（2026-11-13 18:50）

数据源：
  · 外部 9 + arm8/arm11/L6：`C:\\my_projects\\hf_cache\\_capbench\\total610.json`（权威成绩单）
  · 4 个新臂：`D:\\from-laptop\\_021_eval\\*_610_{v3,tool,supp}.jsonl` + 题库映射
图：左 总排名与构成 / 右 19 项能力热力图（v3 八维 + 工具/14 + 工具八子类 + 领域/英文/翻译）
"""
from __future__ import annotations

import collections
import io
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

for _f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    try:
        matplotlib.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

CAP = pathlib.Path(r"C:\my_projects\hf_cache\_capbench")
EVAL = pathlib.Path(r"D:\from-laptop\_021_eval")
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\docs\bench\20261113\总排名-新16-b.png")

DROP = {"M500L_S11", "M500L_REPAIR", "M500L_S12", "M500L_S16"}
NEW = [("armB_S16_B200k_ms", "armB_S16_B200k_ms"),
       ("armB_pro", "armB_pro"),
       ("armB_gen", "armB_gen"),
       ("armB_S12_B500pro", "armB_S12_B500pro")]

TOOL_ORDER = ["工具选择", "参数抽取", "多步编排", "多步编排（3 步）", "不该调用",
              "结果解读", "近似工具消歧", "危险调用拒绝"]
V3_ORDER = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code", "fmt"]
COLS = ["知识/87", "推理/47", "安全/49", "幻觉/14", "情商/18", "创作/30", "代码/25", "格式/15",
        "工具/14", "选择/20", "参数/20", "2步/20", "3步/10", "不该调/20", "结果/8", "消歧/7",
        "危险/20", "领域/140", "英文/30", "翻译/30"]
DENS = [87, 47, 49, 14, 18, 30, 25, 15, 14, 20, 20, 20, 10, 20, 8, 7, 20, 140, 30, 30]


def arm_from_eval(tag: str):
    s = json.loads((EVAL / f"{tag}_610.json").read_text(encoding="utf-8"))["suites"]
    v3 = collections.Counter()
    for line in (EVAL / f"{tag}_610_v3.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            v3[r["dim"]] += 1 if r.get("ok") else 0
    agent = 0
    p599 = EVAL / f"{tag}_v3.jsonl"
    if p599.is_file():
        for line in p599.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("dim") == "agent" and r.get("ok"):
                    agent += 1

    tool_items = json.load(io.open(CAP / "tool_125.json", encoding="utf-8"))
    tool_items = tool_items if isinstance(tool_items, list) else tool_items["items"]
    tc = collections.Counter()
    trows = [json.loads(l) for l in
             (EVAL / f"{tag}_610_tool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for it, row in zip(tool_items, trows):          #: 顺序对齐，避免题库缺 id
        if row.get("ok"):
            tc[it.get("cls")] += 1

    supp_items = json.load(io.open(CAP / "supp_200.json", encoding="utf-8"))
    supp_items = supp_items if isinstance(supp_items, list) else supp_items["items"]
    sc = collections.Counter()
    srows = [json.loads(l) for l in
             (EVAL / f"{tag}_610_supp.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for it, row in zip(supp_items, srows):
        if row.get("ok"):
            sc[it.get("dim")] += 1

    return {
        "label": tag,
        "v3": {k: [v3.get(k, 0), DENS[i]] for i, k in enumerate(V3_ORDER)},
        "agent14": [agent, 14],
        "tool_cls": {k: [tc.get(k, 0), DENS[9 + TOOL_ORDER.index(k)]] for k in TOOL_ORDER},
        "kn": {"domain": [sc.get("domain", 0), 140],
               "english": [sc.get("english", 0), 30],
               "translation": [sc.get("translation", 0), 30]},
        "blocks": {"v3": [s["v3"]["ok"], 285], "tool": [s["tool"]["ok"], 125],
                   "kn": [s["supp"]["ok"], 200]},
        "tot": [s["total"]["ok"], 610],
    }


def main():
    rows = json.loads((CAP / "total610.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if r["label"] not in DROP]
    print(f"保留 {len(rows)} 个原榜模型")
    for tag, _ in NEW:
        d = arm_from_eval(tag)
        rows.append(d)
        print(f"  + {tag}: {d['tot'][0]}/610")
    rows.sort(key=lambda r: -r["tot"][0])

    fig = plt.figure(figsize=(21.5, 9.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 2.0], wspace=0.14)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    y = np.arange(len(rows))
    v3s = [r["blocks"]["v3"][0] for r in rows]
    tls = [r["blocks"]["tool"][0] for r in rows]
    kns = [r["blocks"]["kn"][0] for r in rows]
    ax1.barh(y, v3s, color="#4C72B0", label="v3/285")
    ax1.barh(y, tls, left=v3s, color="#DD8452", label="工具/125")
    ax1.barh(y, kns, left=[a + b for a, b in zip(v3s, tls)], color="#55A868",
             label="知识/英文/翻译 200")
    for yy, r in zip(y, rows):
        t, n = r["tot"]
        ax1.text(t + 3, yy, f"{t}（{t/n:.0%}）", va="center", fontsize=9)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["label"] for r in rows], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 300)
    ax1.set_xlabel("通过题数", fontsize=10)
    ax1.set_title("总排名（610 题）与构成", fontsize=13, pad=10)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(fontsize=8, loc="lower right")

    mat = np.zeros((len(rows), len(COLS)))
    for i, r in enumerate(rows):
        vals = [r["v3"][k][0] for k in V3_ORDER] + [r["agent14"][0]] + \
               [r["tool_cls"][k][0] for k in TOOL_ORDER] + \
               [r["kn"]["domain"][0], r["kn"]["english"][0], r["kn"]["translation"][0]]
        for j, (v, d) in enumerate(zip(vals, DENS)):
            mat[i, j] = 100.0 * v / d
    im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=90)
    ax2.set_xticks(range(len(COLS)))
    ax2.set_xticklabels(COLS, fontsize=7.5, rotation=0)
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r["label"] for r in rows], fontsize=9)
    ax2.set_title("20 项能力（%）· v3 八维 + 工具严口径 + 工具八子类 + 知识/英文/翻译",
                  fontsize=13, pad=10)
    for i in range(len(rows)):
        for j in range(len(COLS)):
            v = mat[i, j]
            ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.8,
                     color="white" if v > 52 else "#333")
    for x in (7.5, 8.5, 16.5):
        ax2.axvline(x, color="#d62728", ls="--", lw=1.0, alpha=0.7)
    cb = fig.colorbar(im, ax=ax2, fraction=0.018, pad=0.01)
    cb.set_label("通过率 %", fontsize=9)

    fig.suptitle("16 个小模型 · 610 题（v3 285 + 工具 125 + 知识/英文/翻译 200）"
                 "—— 4 个未 SFT 基座点换成 4 个新 SFT 臂（v2 修正领域/英文/翻译与工具子类）", fontsize=14, y=0.99)
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print(f"已写 {OUT}")

    payload = [{"label": r["label"], "tot": r["tot"], "blocks": r["blocks"],
                "v3": r["v3"], "agent14": r["agent14"], "tool_cls": r["tool_cls"],
                "kn": r["kn"]} for r in rows]
    json.dump(payload, io.open(OUT.with_suffix(".json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("榜单：")
    for r in rows:
        t, n = r["tot"]
        print(f"  {r['label']:<26}{t:>4}/{n}  {t/n:>6.1%}")


if __name__ == "__main__":
    main()
