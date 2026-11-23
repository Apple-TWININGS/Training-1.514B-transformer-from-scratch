# -*- coding: utf-8 -*-
"""按最新要求重排：**列 = 模型，行 = 小分**，不放领域分。

表头不旋转（旋转的那版看着累），用换行 + 行高解决；
模型名去掉括号说明，只留短名。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

OUT = pathlib.Path(r"docs\bench\board610-v2.xlsx")
ROWS = [("knowledge", "知识/87"), ("reasoning", "推理/47"), ("safety", "安全/49"),
        ("halluc", "抗幻觉/14"), ("eq", "共情/18"), ("creative", "创作/30"),
        ("code", "代码/25"), ("fmt", "格式/15"), ("english", "英语/30"),
        ("translation", "翻译/30"), ("agent", "工具/125")]

OURS = json.loads(pathlib.Path(r"dist\20261122\review\v56_ours.json").read_text(encoding="utf-8"))
BOARD = json.loads(pathlib.Path(r"docs\bench\board610.json").read_text(encoding="utf-8"))
NICE = {"sft_v4": "v4", "v810": "v8.10", "v812": "v8.12", "v89": "v8.9", "v83": "v8.3",
        "v83patch": "v8.3+补", "v6d": "v6d", "v7b": "v7b", "v4plus": "v4plus",
        "armB_S16_B200k_ms5": "臂ms5", "armB_S16_B200k_ms6": "臂ms6",
        "armB_S16_B200k_ms": "臂ms", "armB_S16_B200k_ms7": "臂ms7",
        "armB_gen": "臂gen", "armB_pro": "臂pro", "armB_S12_B500pro": "臂B500pro"}


def short(name: str) -> str:
    n = re.sub(r"（[^）]*）|\([^)]*\)", "", name).strip()
    return n.replace("DeepSeek-R1-Distill-Qwen-", "R1-").replace("-Instruct", "-I").strip()


def main() -> None:
    cols = []
    for r in BOARD["rows"]:
        if any(k in r["model"] for k in ("1.5B SFT", "1.5B base", "armB", "s16_arm",
                                         "ms9", "ms10", "ms11", "ms14")):
            continue
        dims = r.get("dims") or {}
        if (dims.get("domain") or [0, 0])[1] == 0:
            continue
        dom = dims["domain"]
        cols.append({"name": short(r["model"]), "scope": r["total"] - dom[0],
                     "sn": r["n"] - dom[1], "dims": dims,
                     "ours": False})
    for x in OURS:
        cols.append({"name": NICE.get(x["name"], x["name"]), "scope": x["scope"],
                     "sn": x["scope_n"], "dims": x["dims"],
                     "ours": not x["name"].startswith("arm")})
    for c in cols:
        c["rate"] = c["scope"] / (c["sn"] or 1)
    cols.sort(key=lambda c: -c["rate"])

    wb = Workbook()
    ws = wb.active
    ws.title = "小分对照"
    ws.append(["维度"] + [c["name"] for c in cols])

    def add(label: str, vals: list, bold: bool = False, pct: bool = False) -> None:
        ws.append([label] + vals)
        r = ws.max_row
        if bold:
            for cc in range(1, len(vals) + 2):
                ws.cell(row=r, column=cc).font = Font(bold=True)

    add("范围内/470", [c["scope"] for c in cols], bold=True)
    add("得分率", [round(c["rate"], 4) for c in cols], bold=True, pct=True)
    for key, label in ROWS:
        add(label, [((c["dims"].get(key) or [0, 0])[0]) for c in cols])

    #: 我方列标绿
    for j, c in enumerate(cols, start=2):
        if c["ours"]:
            for i in range(1, ws.max_row + 1):
                ws.cell(row=i, column=j).fill = PatternFill("solid", fgColor="E8F5E9")
    #: 百分比格式
    for j in range(2, len(cols) + 2):
        ws.cell(row=3, column=j).number_format = "0.0%"

    ws.freeze_panes = "B3"
    ws.column_dimensions["A"].width = 12
    for j in range(2, len(cols) + 2):
        ws.column_dimensions[get_column_letter(j)].width = 9
    ws.row_dimensions[1].height = 36
    for j in range(1, len(cols) + 2):
        ws.cell(row=1, column=j).font = Font(bold=True)
        ws.cell(row=1, column=j).alignment = Alignment(horizontal="center", wrap_text=True,
                                                       vertical="center")

    ws3 = wb.create_sheet("说明")
    for k, v in [
        ("读法", "列 = 模型（按范围内得分从高到低排）；行 = 各维度判对题数；绿底 = 我方模型"),
        ("主分口径", "范围内 = 原610 − 领域 140；满分 470（领域分不在此表）"),
        ("判据", "全榜统一 v5.6；我方 21 个模型已用同一判据重判"),
        ("v8.10 双数", "v5.6：167/470 = 35.5%；严格复核（LLM 逐题读答案）：98/470 = 20.9%"),
        ("为何扣领域", "140 道是工程计价/招标/验收/财务公式/艺术史/古汉语等；我方已按指示删除"
                  "镍铁/象屿/OSS/印尼/海关 等领域数据，属未训练内容"),
        ("旧表", "board610.xlsx 等三个已移入 docs/bench/_archive_20261122/"),
    ]:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 16
    ws3.column_dimensions["B"].width = 100

    wb.save(OUT)
    print(f"{len(cols)} 个模型 × {ws.max_row - 1} 行小分 → {OUT}")
    print("模型顺序（前 12）：", " · ".join(c["name"] for c in cols[:12]))


if __name__ == "__main__":
    main()
