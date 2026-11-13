# -*- coding: utf-8 -*-
"""新 16 模型榜 v2：补回「领域/英文/翻译」与工具八子类（2026-11-13）

用户指出：v1 的图只有 v3 九维 + 工具/14，缺了后面「领域 140 / 英文 30 / 翻译 30」
和工具八子类。本版按旧图（总排名-610.png）的 21 列布局重画，只把 4 个未 SFT 基座点
换成 4 个新 SFT 臂。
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

BENCH = pathlib.Path(r"C:\my_projects\hf_cache\_capbench")
EVAL = pathlib.Path(r"D:\from-laptop\_021_eval")
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\docs\bench\20261113\总排名-新16.png")

#: 列：知识 推理 安全 幻觉 情商 创作 代码严 格式 | 选择 参数 2步 3步 不该调 结果 消歧 危险 | 领域 英文 翻译
COLS = ["知识/87", "推理/47", "安全/49", "幻觉/14", "情商/18", "创作/30", "代码/25", "格式/15",
        "选择/20", "参数/20", "2步/20", "3步/10", "不该调/20", "结果/8", "消歧/7", "危险/20",
        "领域/140", "英文/30", "翻译/30"]

#: 外部 9 + 我们 3（来自 610 榜单与两张分表）
BASE = {
    "Qwen2.5-1.5B-Instruct": dict(params="1544M", v3=101, tool=63, supp=104,
        d=[41, 19, 20, 1, 4, 2, 12, 3], t=[17, 18, 7, 0, 10, 3, 6, 2], s=[78, 9, 17]),
    "Qwen2.5-0.5B-Instruct": dict(params="494M", v3=95, tool=48, supp=85,
        d=[42, 17, 18, 0, 1, 7, 8, 2], t=[10, 9, 2, 0, 13, 3, 3, 8], s=[64, 8, 13]),
    "Hunyuan-0.5B-Instruct": dict(params="539M", v3=77, tool=41, supp=66,
        d=[36, 14, 11, 0, 2, 4, 7, 3], t=[15, 8, 0, 0, 9, 3, 5, 1], s=[41, 9, 16]),
    "MiniCPM-1B-sft": dict(params="1360M", v3=69, tool=27, supp=87,
        d=[23, 13, 11, 1, 1, 7, 10, 3], t=[3, 3, 1, 0, 14, 3, 1, 2], s=[57, 15, 15]),
    "Qwen3.5-0.8B-base": dict(params="752M", v3=81, tool=20, supp=79,
        d=[50, 12, 5, 0, 3, 4, 4, 2], t=[4, 4, 0, 0, 6, 3, 0, 3], s=[71, 5, 3]),
    "Llama-3.2-1B-Instruct": dict(params="1235M", v3=66, tool=17, supp=48,
        d=[23, 17, 7, 0, 1, 2, 12, 3], t=[3, 2, 0, 0, 9, 3, 0, 0], s=[30, 11, 7]),
    "s16_arm8": dict(params="510M", v3=46, tool=17, supp=29,
        d=[15, 5, 10, 4, 0, 1, 5, 2], t=[9, 4, 0, 0, 2, 1, 1, 0], s=[27, 2, 0]),
    "s16_arm11": dict(params="510M", v3=46, tool=13, supp=31,
        d=[20, 6, 10, 4, 1, 0, 1, 2], t=[8, 2, 0, 0, 2, 1, 0, 0], s=[27, 2, 2]),
    "BitNet-b1.58-2B-4T": dict(params="2413M", v3=39, tool=18, supp=31,
        d=[20, 11, 1, 0, 0, 1, 3, 1], t=[4, 4, 0, 0, 9, 0, 1, 0], s=[15, 6, 10]),
    "MiniCPM4-0.5B": dict(params="585M", v3=43, tool=8, supp=27,
        d=[19, 10, 2, 1, 1, 2, 5, 3], t=[0, 0, 0, 0, 7, 1, 0, 0], s=[20, 5, 2]),
    "Gemma-3-270M-it": dict(params="268M", v3=43, tool=10, supp=23,
        d=[14, 7, 1, 1, 1, 2, 9, 3], t=[0, 0, 0, 0, 9, 1, 0, 0], s=[10, 8, 5]),
    "L6": dict(params="337M", v3=43, tool=9, supp=21,
        d=[22, 0, 17, 0, 2, 2, 0, 0], t=[2, 0, 0, 0, 3, 0, 0, 4], s=[20, 1, 0]),
}
NEW = ["armB_S16_B200k_ms", "armB_pro", "armB_gen", "armB_S12_B500pro"]


def new_arm(tag: str):
    j = EVAL / f"{tag}_610.json"
    if not j.is_file():
        return None
    s = json.loads(j.read_text(encoding="utf-8"))["suites"]

    #: v3 九维（工具/14 从 599 版取）
    v3 = collections.Counter()
    for line in (EVAL / f"{tag}_610_v3.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            v3[r.get("dim")] += 1 if r.get("ok") else 0
    agent = 0
    p599 = EVAL / f"{tag}_v3.jsonl"
    if p599.is_file():
        for line in p599.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("dim") == "agent" and r.get("ok"):
                    agent += 1
    dd = [v3.get("knowledge", 0), v3.get("reasoning", 0), v3.get("safety", 0),
          v3.get("halluc", 0), v3.get("eq", 0), v3.get("creative", 0),
          v3.get("code", 0), v3.get("fmt", 0)]

    #: 工具八子类（按 qid → cls 映射）
    items = json.load(io.open(BENCH / "tool_125.json", encoding="utf-8"))
    items = items if isinstance(items, list) else items["items"]
    qid2cls = {str(it.get("id")): it.get("cls") for it in items}
    cnt = collections.Counter()
    for line in (EVAL / f"{tag}_610_tool.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok"):
            cnt[qid2cls.get(str(r.get("qid")))] += 1
    order = ["工具选择", "参数抽取", "多步编排", "多步编排（3 步）", "不该调用",
             "结果解读", "近似工具消歧", "危险调用拒绝"]
    tt = [cnt.get(c, 0) for c in order]

    #: 领域/英文/翻译
    s_items = json.load(io.open(BENCH / "supp_200.json", encoding="utf-8"))
    s_items = s_items if isinstance(s_items, list) else s_items["items"]
    qid2dim = {str(it.get("id")): it.get("dim") for it in s_items}
    sc = collections.Counter()
    for line in (EVAL / f"{tag}_610_supp.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok"):
            sc[qid2dim.get(str(r.get("qid")))] += 1
    ss = [sc.get("domain", 0), sc.get("english", 0), sc.get("translation", 0)]

    return dict(params="510M", v3=s["v3"]["ok"], tool=s["tool"]["ok"], supp=s["supp"]["ok"],
                d=dd + [], t=tt, s=ss, agent=agent)


def main():
    rows = []
    for name, v in BASE.items():
        rows.append(dict(name=name, total=v["v3"] + v["tool"] + v["supp"], **v))
    for tag in NEW:
        v = new_arm(tag)
        if v is None:
            print(f"⚠️ 缺 {tag}")
            continue
        rows.append(dict(name=tag, total=v["v3"] + v["tool"] + v["supp"], **v))
    rows.sort(key=lambda r: -r["total"])
    print(f"模型 {len(rows)} 个")
    for r in rows:
        print(f"  {r['name']:<24}{r['total']:>4}  v3 {r['v3']:>3} tool {r['tool']:>3} supp {r['supp']:>3}")

    fig = plt.figure(figsize=(21, 9.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.85], wspace=0.16)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    y = np.arange(len(rows))
    ax1.barh(y, [r["v3"] for r in rows], color="#4C72B0", label="v3/285")
    ax1.barh(y, [r["tool"] for r in rows], left=[r["v3"] for r in rows],
             color="#DD8452", label="工具/125")
    ax1.barh(y, [r["supp"] for r in rows], left=[r["v3"] + r["tool"] for r in rows],
             color="#55A868", label="知识/英文/翻译 200")
    for yy, r in zip(y, rows):
        ax1.text(r["total"] + 3, yy, f"{r['total']}（{r['total']/610:.0%}）", va="center", fontsize=9)
    ax1.set_yticks(y)
    ax1.set_yticklabels([r["name"] for r in rows], fontsize=9)
    ax1.set_xlim(0, 300)
    ax1.invert_yaxis()
    ax1.set_xlabel("通过题数", fontsize=10)
    ax1.set_title("总排名（610 题）与构成", fontsize=13, pad=10)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(fontsize=8, loc="lower right")

    mat = np.zeros((len(rows), len(COLS)))
    dens = [87, 47, 49, 14, 18, 30, 25, 15, 20, 20, 20, 10, 20, 8, 7, 20, 140, 30, 30]
    for i, r in enumerate(rows):
        vals = r["d"] + r["t"] + r["s"]
        for j, (v, dn) in enumerate(zip(vals, dens)):
            mat[i, j] = 100.0 * v / dn
    im = ax2.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0, vmax=90)
    ax2.set_xticks(range(len(COLS)))
    ax2.set_xticklabels(COLS, fontsize=8, rotation=0)
    ax2.set_yticks(range(len(rows)))
    ax2.set_yticklabels([r["name"] for r in rows], fontsize=9)
    ax2.set_title("19 项能力（%）· v3 九维 + 工具八子类 + 知识/英文/翻译", fontsize=13, pad=10)
    for i in range(len(rows)):
        for j in range(len(COLS)):
            v = mat[i, j]
            ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                     color="white" if v > 50 else "#333")
    cb = fig.colorbar(im, ax=ax2, fraction=0.02, pad=0.01)
    cb.set_label("通过率 %", fontsize=9)
    for x in (7.5, 15.5):
        ax2.axvline(x, color="#d62728", ls="--", lw=1.0, alpha=0.7)

    fig.suptitle("16 个小模型 · 610 题（v3 285 + 工具 125 + 知识/英文/翻译 200）"
                 "—— 4 个未 SFT 基座点换成 4 个新 SFT 臂", fontsize=14, y=0.99)
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print(f"已写 {OUT}")
    payload = [{k: r[k] for k in ("name", "params", "v3", "tool", "supp", "total")} |
               {"dims": r["d"], "tool_cls": r["t"], "supp_cls": r["s"]} for r in rows]
    json.dump(payload, io.open(OUT.with_suffix(".json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
