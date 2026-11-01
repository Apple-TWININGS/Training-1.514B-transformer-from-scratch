# -*- coding: utf-8 -*-
"""生成《三代对照：老 336M / 新 336M / 500M》文档。

数据来源：`docs/bench/排行榜.json`（judge v2 + 代码净化闸，同一把尺子）+ 各轮 done.json。
只做"摆事实"：谁多少分、每维多少、差在哪；**不挑着看**（老/新/500 的臂全列出来）。
"""
from __future__ import annotations

import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent
BOARD = R / "docs" / "bench" / "排行榜.json"
OUT = R / "docs" / "三代对照-老336-新336-500M.md"

#: 代际归类
OLD_336 = {"L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "N9A", "N9B",
           "xlv16", "xlv17", "xlv11", "xlv8", "xlclong", "xlSFv3ctl", "xlSFv3e60", "xlv16",
           "sftXL-v4xl", "r22L"}
NEW_336 = {"N336S", "N336S2", "N336S3", "N336S4", "N336S5", "N336S6", "N336S7", "N336S8"}
M500 = {"M500L_S2", "M500L_S3", "M500L_S4", "M500L_S5", "M500L_S6", "M500L_S7", "M500L_S8",
        "M500L_S8", "M500L_S"}
EXT = {"qwen08base", "hunyuan-05b"}


def gen_of(arm: str) -> str:
    if arm in M500 or arm.startswith("M500L"):
        return "500M"
    if arm in NEW_336 or (arm.startswith("N336")):
        return "新 336M"
    if arm in EXT:
        return "外部基线"
    return "老 336M"


def main() -> int:
    board = json.loads(BOARD.read_text(encoding="utf-8"))
    dims_f = board["final"]["dims"]
    dims_m = board["midterm"]["dims"]

    fin = {r["arm"]: r for r in board["final"]["rows"]}
    mid = {r["arm"]: r for r in board["midterm"]["rows"]}

    L = ["# 三代对照：老 336M / 新 336M / 500M", "",
         "> 同一把尺子：**judge v2 + 代码净化闸**（2026-10-18 起，所有臂都重算过）。",
         "> 期末 118 题与训练集零重合；期中 219 题已排除训练过的 81 题。",
         "> 本文件只做「摆事实」：每代所有臂都列，不挑好的说。", ""]

    # ---------------- 一、三代是什么
    L += ["## 一、三代各自是什么", "",
          "| 代 | 预训练底座 | 参数量 | 预训练量 | 耗时 | 最终 val |",
          "|---|---|---:|---:|---:|---:|",
          "| **老 336M** | `xl336m` / `v4xl`（2026-10 前那套语料） | 336M | 约 6B（多条补课线） | — | — |",
          "| **新 336M** | `N336`（65k 词表 · modern 栈 · Muon） | **337,694,720** | **6.0B token** | **45.3 h** | **2.2450** |",
          "| **500M** | `M500L`（legacy 栈 · AdamW · 序列 4096） | **509,678,080** | **10.0B token** | — | **2.2042** |",
          ""]

    # ---------------- 二、总表（期末）
    L += ["## 二、期末 118 题（定论分，维度等权排序）", "",
          "| # | 代 | 臂 | 规模 | 维度等权 | 逐题 | " + " | ".join(f"`{d}`" for d in dims_f) + " |",
          "|---" * (len(dims_f) + 5) + "|"]
    for i, arm in enumerate(sorted(fin, key=lambda a: -fin[a]["dimeq"]), 1):
        r = fin[arm]
        cells = " | ".join(f'{r["dims"][d]["ok"]}/{r["dims"][d]["n"]}' for d in dims_f)
        L.append(f'| {i} | {gen_of(arm)} | `{arm}` | {r["size"]} | **{r["dimeq"]}%** | '
                 f'{r["strict"]}% | {cells} |')
    L.append("")

    # ---------------- 三、总表（期中）
    L += ["## 三、期中 219 题（过程分，已排除训练过的题）", "",
          "| # | 代 | 臂 | 规模 | 维度等权 | 逐题 | " + " | ".join(f"`{d}`" for d in dims_m) + " |",
          "|---" * (len(dims_m) + 5) + "|"]
    for i, arm in enumerate(sorted(mid, key=lambda a: -mid[a]["dimeq"]), 1):
        r = mid[arm]
        cells = " | ".join(f'{r["dims"][d]["ok"]}/{r["dims"][d]["n"]}' for d in dims_m)
        L.append(f'| {i} | {gen_of(arm)} | `{arm}` | {r["size"]} | **{r["dimeq"]}%** | '
                 f'{r["strict"]}% | {cells} |')
    L.append("")

    # ---------------- 四、同桶对照
    buckets = ["S2", "S3", "S4", "S5", "S6", "S7", "S8"]
    L += ["## 四、同教学桶对照（新 336M vs 500M）", "",
          "| 桶 | 新336 期末 | 500M 期末 | 差 | 新336 期中 | 500M 期中 | 差 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    d_f, d_m = [], []
    for b in buckets:
        n3, m5 = f"N336S{b[1:]}", f"M500L_{b}"
        a, c = fin.get(n3, {}).get("dimeq"), fin.get(m5, {}).get("dimeq")
        x, y = mid.get(n3, {}).get("dimeq"), mid.get(m5, {}).get("dimeq")
        def fmt(v):
            return f"{v}%" if v is not None else "—"
        def diff(p, q):
            return f"{q-p:+.1f}" if (p is not None and q is not None) else "—"
        L.append(f"| {b} | {fmt(a)} | {fmt(c)} | {diff(a, c)} | {fmt(x)} | {fmt(y)} | {diff(x, y)} |")
        if a is not None and c is not None:
            d_f.append(c - a)
        if x is not None and y is not None:
            d_m.append(y - x)
    if d_f:
        L.append(f"| **平均** | — | — | **{sum(d_f)/len(d_f):+.1f}** | — | — | "
                 f"**{sum(d_m)/len(d_m):+.1f}** |")
    L += ["", "> ⚠️ 口径提醒：这七桶里 **500M 是从纯预训练底座起跑**、"
              "**新 336M 是从已做过一轮 SFT 的 `N336S` 起跑**（不对称）。",
          "> 对称版（`M500L_S` 先补基础 SFT，再跑 S2–S8）正在训练，跑完会补进这张表。", ""]

    # ---------------- 五、读法
    L += ["## 五、怎么读这三代", "",
          "1. **容量确实值钱**：同桶下 500M 期末平均领先新 336M **约 9 分**；",
          "2. **但容量买不到单维最优**：`S3`（纯安全桶）在 500M 上反而更差（6.4% vs 9.9%），"
          "说明「单维猛攻伤总分」与容量无关；",
          "3. **老 336M 不是被淘汰**：`L6` 期末 23.2% 仍高于多数新 336M 臂 —— 它的优势来自**更多轮补课**，"
          "不是底座更好；",
          "4. **期末 vs 期中测的不是同一件事**：期末最好的 500M 臂是 `S2`（28.0%），"
          "期中最好是 `S8`（22.6%）—— 期末考「少犯错」，期中考「多覆盖」。", ""]

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"→ {OUT}")
    print("\n".join(L[:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
