# -*- coding: utf-8 -*-
"""新 16 模型榜：拆成两张图 + 补「代码宽」列（2026-11-13 19:10）

图 A：总排名（左栏）+ v3 八维 + 工具/14 + 代码宽/25（10 列）
图 B：工具八子类 + 领域/140 + 英文/30 + 翻译/30（11 列）

数据：total610.json（外部与旧臂）、code_relaxed.json（外部代码宽）、
      4 个新臂的 _021_eval jsonl（代码宽用 relaxed 判据离线重判）
"""
from __future__ import annotations

import collections
import io
import json
import os
import pathlib
import sys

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

REPO = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")
CAP = pathlib.Path(r"C:\my_projects\hf_cache\_capbench")
EVAL = pathlib.Path(r"D:\from-laptop\_021_eval")
OUTA = REPO / "docs/bench/20261113/总排名-新16-A-总表.png"
OUTB = REPO / "docs/bench/20261113/总排名-新16-B-细分.png"

DROP = {"M500L_S11", "M500L_REPAIR", "M500L_S12", "M500L_S16"}
NEW = ["armB_S16_B200k_ms5", "armB_pro", "armB_gen", "armB_S12_B500pro"]
TOOL_ORDER = ["工具选择", "参数抽取", "多步编排", "多步编排（3 步）", "不该调用",
              "结果解读", "近似工具消歧", "危险调用拒绝"]
V3_ORDER = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code", "fmt"]
DENS_V3 = [87, 47, 49, 14, 18, 30, 25, 15]


def relaxed_code_for_arm(tag: str) -> int:
    """用 relaxed 判据重判该臂的 25 道代码题。"""
    for k in ("BENCH_IGNORE_LEN", "BENCH_IGNORE_FMT", "BENCH_CODE_RELAXED"):
        os.environ[k] = "1"
    sys.path.insert(0, str(REPO))
    from research.bench_judge import judge_item

    items = json.load(io.open(REPO / "docs/bench/bench300-v3.json", encoding="utf-8"))
    items = items if isinstance(items, list) else items["items"]
    by_q = {it["q"]: it for it in items if it.get("dim") == "code"}
    ok = 0
    p = EVAL / f"{tag}_610_v3.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("dim") != "code":
            continue
        it = by_q.get(r.get("q"))
        if it is None:
            continue
        try:
            v = judge_item(it, r.get("text") or "")
        except Exception:
            v = {"ok": False}
        ok += 1 if v.get("ok") else 0
    return ok


def arm_from_eval(tag: str):
    s = json.loads((EVAL / f"{tag}_610.json").read_text(encoding="utf-8"))["suites"]
    v3 = collections.Counter()
    for line in (EVAL / f"{tag}_610_v3.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            v3[r["dim"]] += 1 if r.get("ok") else 0
    agent = 0
    short = tag.replace("armB_S16_B200k_", "")
    p_agent = EVAL / ("agent_" + short + ".json")
    if p_agent.is_file():
        try:
            agent = int(json.loads(p_agent.read_text(encoding="utf-8")).get("ok", 0))
        except Exception:
            agent = 0
    p599 = EVAL / (tag + "_v3.jsonl")
    if agent == 0 and p599.is_file():
        for line in p599.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("dim") == "agent" and r.get("ok"):
                    agent += 1

    tool_items = json.load(io.open(CAP / "tool_125.json", encoding="utf-8"))
    tool_items = tool_items if isinstance(tool_items, list) else tool_items["items"]
    trows = [json.loads(l) for l in
             (EVAL / f"{tag}_610_tool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tc = collections.Counter()
    for it, row in zip(tool_items, trows):
        if row.get("ok"):
            tc[it.get("cls")] += 1

    supp_items = json.load(io.open(CAP / "supp_200.json", encoding="utf-8"))
    supp_items = supp_items if isinstance(supp_items, list) else supp_items["items"]
    srows = [json.loads(l) for l in
             (EVAL / f"{tag}_610_supp.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sc = collections.Counter()
    for it, row in zip(supp_items, srows):
        if row.get("ok"):
            sc[it.get("dim")] += 1

    return {
        "label": tag,
        "v3": {k: [v3.get(k, 0), DENS_V3[i]] for i, k in enumerate(V3_ORDER)},
        "agent14": [agent, 14],
        "code_wide": relaxed_code_for_arm(tag),
        "tool_cls": {k: [tc.get(k, 0), {"工具选择": 20, "参数抽取": 20, "多步编排": 20,
                                        "多步编排（3 步）": 10, "不该调用": 20, "结果解读": 8,
                                        "近似工具消歧": 7, "危险调用拒绝": 20}[k]]
                     for k in TOOL_ORDER},
        "kn": {"domain": [sc.get("domain", 0), 140], "english": [sc.get("english", 0), 30],
               "translation": [sc.get("translation", 0), 30]},
        "blocks": {"v3": [s["v3"]["ok"], 285], "tool": [s["tool"]["ok"], 125],
                   "kn": [s["supp"]["ok"], 200]},
        "tot": [s["total"]["ok"], 610],
    }


def heatmap(ax, rows, cols, dens, values, title, fs=11):
    mat = np.zeros((len(rows), len(cols)))
    for i, vals in enumerate(values):
        for j, (v, d) in enumerate(zip(vals, dens)):
            mat[i, j] = 100.0 * v / d
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=90)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=fs, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in rows], fontsize=fs)
    ax.set_title(title, fontsize=fs + 2, pad=10)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=fs - 3,
                    color="white" if v > 52 else "#333")
    return im


def main():
    rows = [r for r in json.loads((CAP / "total610.json").read_text(encoding="utf-8"))
            if r["label"] not in DROP]
    wide = {d["label"]: d["relaxed"] for d in
            json.loads((CAP / "code_relaxed.json").read_text(encoding="utf-8"))}
    for r in rows:
        r["code_wide"] = wide.get(r["label"], 0)
    for tag in NEW:
        d = arm_from_eval(tag)
        rows.append(d)
        print(f"+ {tag}: {d['tot'][0]}/610 · 代码宽 {d['code_wide']}/25")
    rows.sort(key=lambda r: -r["tot"][0])

    #: 图 A：总排名 + v3 八维 + 工具/14 + 代码宽
    fig = plt.figure(figsize=(19.0, 9.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.28)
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
    ax1.set_yticklabels([r["label"] for r in rows], fontsize=11)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 300)
    ax1.set_xlabel("通过题数", fontsize=10)
    ax1.set_title("总排名（610 题）与构成", fontsize=13, pad=10)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(fontsize=8, loc="lower right")

    #: 列顺序必须与取值顺序一致：v3 八维 → 代码宽 → 工具/14
    cols_a = ["知识/87", "推理/47", "安全/49", "幻觉/14", "情商/18", "创作/30",
              "代码/25", "格式/15", "代码宽/25", "工具/14"]
    dens_a = [87, 47, 49, 14, 18, 30, 25, 15, 25, 14]
    vals_a = []
    for r in rows:
        v = [r["v3"][k][0] for k in V3_ORDER]      #: 知识 推理 安全 幻觉 情商 创作 代码 格式
        vals_a.append(v + [r["code_wide"], r["agent14"][0]])
    im = heatmap(ax2, rows, cols_a, dens_a, vals_a, "v3 八维 + 代码宽 + 工具/14（%）", fs=13)
    for x in (8.5,):
        ax2.axvline(x, color="#d62728", ls="--", lw=1.0, alpha=0.7)
    fig.colorbar(im, ax=ax2, fraction=0.03, pad=0.02).set_label("通过率 %", fontsize=9)
    fig.suptitle("新 16 模型榜 · A 总表（610 题 = v3 285 + 工具 125 + 知识/英文/翻译 200）",
                 fontsize=14, y=1.0)
    fig.savefig(OUTA, dpi=150, bbox_inches="tight")
    print(f"已写 {OUTA}")

    #: 图 B：工具八子类 + 领域/英文/翻译
    fig2 = plt.figure(figsize=(17.0, 9.4))
    ax3 = fig2.add_subplot(1, 1, 1)
    cols_b = ["选择/20", "参数/20", "2步/20", "3步/10", "不该调/20", "结果/8",
              "消歧/7", "危险/20", "领域/140", "英文/30", "翻译/30"]
    dens_b = [20, 20, 20, 10, 20, 8, 7, 20, 140, 30, 30]
    vals_b = [[r["tool_cls"][k][0] for k in TOOL_ORDER] +
              [r["kn"]["domain"][0], r["kn"]["english"][0], r["kn"]["translation"][0]]
              for r in rows]
    im2 = heatmap(ax3, rows, cols_b, dens_b, vals_b, "工具八子类 + 知识/英文/翻译（%）", fs=13)
    ax3.axvline(7.5, color="#d62728", ls="--", lw=1.0, alpha=0.7)
    fig2.colorbar(im2, ax=ax3, fraction=0.03, pad=0.02).set_label("通过率 %", fontsize=9)
    fig2.suptitle("新 16 模型榜 · B 细分（工具 125 的八子类 + 知识 200 的三块）", fontsize=14, y=0.99)
    fig2.savefig(OUTB, dpi=150, bbox_inches="tight")
    print(f"已写 {OUTB}")

    payload = [{"label": r["label"], "tot": r["tot"], "blocks": r["blocks"], "v3": r["v3"],
                "agent14": r["agent14"], "code_wide": r["code_wide"],
                "tool_cls": r["tool_cls"], "kn": r["kn"]} for r in rows]
    json.dump(payload, io.open(OUTA.with_suffix(".json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
