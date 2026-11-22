# -*- coding: utf-8 -*-
"""最终版：**行 = 模型，列 = 小分**，不含领域列。

（上一版我把"列是模型"理解成了模型横向铺开，41 列太宽；这里转回来。）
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
DIMS = [("knowledge", "知识/87"), ("reasoning", "推理/47"), ("safety", "安全/49"),
        ("halluc", "抗幻觉/14"), ("eq", "共情/18"), ("creative", "创作/30"),
        ("code", "代码/25"), ("fmt", "格式/15"), ("english", "英语/30"),
        ("translation", "翻译/30"), ("agent", "工具/125")]

OURS = json.loads(pathlib.Path(r"dist\20261122\review\v56_ours.json").read_text(encoding="utf-8"))
BOARD = json.loads(pathlib.Path(r"docs\bench\board610.json").read_text(encoding="utf-8"))
NICE = {"sft_v4": "我方 v4", "v810": "我方 v8.10", "v812": "我方 v8.12", "v89": "我方 v8.9",
        "v83": "我方 v8.3", "v83patch": "我方 v8.3+补课", "v6d": "我方 v6d", "v7b": "我方 v7b",
        "v4plus": "我方 v4plus", "armB_S16_B200k_ms5": "500M 臂 ms5",
        "armB_S16_B200k_ms6": "500M 臂 ms6", "armB_S16_B200k_ms": "500M 臂 ms",
        "armB_S16_B200k_ms7": "500M 臂 ms7", "armB_gen": "500M 臂 gen",
        "armB_pro": "500M 臂 pro", "armB_S12_B500pro": "500M 臂 B500pro"}


def short(n: str) -> str:
    return re.sub(r"（[^）]*）|\([^)]*\)", "", n).strip().replace(
        "DeepSeek-R1-Distill-Qwen-", "R1-").replace("-Instruct", "-I")


def main() -> None:
    rows = []
    for r in BOARD["rows"]:
        if "1.5B base" in r["model"]:
            continue
        #: 我方已有重判结果的（SFT 各版 + armB 各臂）跳过，避免重复；
        #: ms9/ms10/ms11/ms14 只在这份底稿里有，要捞进来
        if any(k in r["model"] for k in ("1.5B SFT", "armB", "s16_arm", "ms9", "ms10", "ms11", "ms14")):
            continue
        dims = r.get("dims") or {}
        dom = dims.get("domain") or [0, 0]
        if dom[1] == 0:
            continue
        api = ("API" in (r.get("params") or "") or "API" in r["model"] or "锚点" in r["model"])
        rows.append({"name": short(r["model"]), "total": r["total"], "scope": r["total"] - dom[0],
                     "sn": r["n"] - dom[1], "dims": dims,
                     "cat": "大模型 API" if api else "外部小模型", "note": ""})
    #: 我方只上榜：1.5B 取最好的 5 个 + 500M 臂取最好的 2 个
    ours_15b = sorted([x for x in OURS if not x["name"].startswith("arm")],
                      key=lambda x: -(x["scope"] / (x["scope_n"] or 1)))[:5]
    ours_arm = sorted([x for x in OURS if x["name"].startswith("arm")],
                      key=lambda x: -(x["scope"] / (x["scope_n"] or 1)))[:2]
    for x in ours_15b + ours_arm:
        rows.append({"name": NICE.get(x["name"], x["name"]), "total": x["total"], "scope": x["scope"],
                     "sn": x["scope_n"], "dims": x["dims"],
                     "cat": "500M 臂" if x["name"].startswith("arm") else "我方 SFT", "note": ""})
    for r in rows:
        r["rate"] = r["scope"] / (r["sn"] or 1)
        if r["name"] == "我方 v8.10":
            r["note"] = "严格复核 98/470=20.9%"
    rows.sort(key=lambda r: -r["rate"])

    wb = Workbook()
    ws = wb.active
    ws.title = "610榜-不含领域"
    head = ["#", "模型", "原610", "范围内/470", "得分率"] + [zh for _, zh in DIMS] + ["类别", "备注"]
    ws.append(head)
    for i, r in enumerate(rows, 1):
        line = [i, r["name"], r["total"], r["scope"], round(r["rate"], 4)]
        line += [((r["dims"].get(k) or [0, 0])[0]) for k, _ in DIMS]
        line += [r["cat"], r["note"]]
        ws.append(line)
        if r["cat"] in ("我方 SFT", "500M 臂"):
            for c in range(1, len(head) + 1):
                ws.cell(row=ws.max_row, column=c).fill = PatternFill("solid", fgColor="E8F5E9")
    for i in range(2, len(rows) + 2):
        ws.cell(row=i, column=5).number_format = "0.0%"

    ws.freeze_panes = "D2"
    for c in range(1, len(head) + 1):
        ws.cell(row=1, column=c).font = Font(bold=True)
        ws.cell(row=1, column=c).alignment = Alignment(horizontal="center", wrap_text=True,
                                                       vertical="center")
        ws.column_dimensions[get_column_letter(c)].width = 9
    ws.column_dimensions["A"].width = 4
    ws.column_dimensions["B"].width = 26
    ws.column_dimensions["C"].width = 11
    ws.column_dimensions["D"].width = 9
    ws.column_dimensions[get_column_letter(len(head) - 1)].width = 12
    ws.column_dimensions[get_column_letter(len(head))].width = 24
    ws.row_dimensions[1].height = 30

    ws3 = wb.create_sheet("说明")
    for k, v in [
        ("读法", "行 = 模型（按范围内得分从高到低）；列 = 各维度判对题数；绿底 = 我方"),
        ("主分口径", "范围内 = 原610 − 领域 140；满分 470；领域分不入表"),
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
    print(f"{len(rows)} 行 × {len(head)} 列 → {OUT}")
    for i, r in enumerate(rows[:6], 1):
        print(f"  #{i} {r['name'][:22]:22s} {r['scope']:>3d}/470 {r['rate']:6.1%}")


if __name__ == "__main__":
    main()
