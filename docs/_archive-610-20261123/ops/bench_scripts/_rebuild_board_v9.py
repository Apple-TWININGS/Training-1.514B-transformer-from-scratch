# -*- coding: utf-8 -*-
"""按用户判断调整：主排序改回 **原610**（不改任何分数，只换排序 + 加两列名次）。

理由：事后扣掉某个维度来让排名好看，方法上站不住；610 是一张没动过的统一卷，
拿它做公开排名更硬。470 保留为「我们业务范围内」的参考列。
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
SRC = pathlib.Path(r"docs\bench\board610.json")
DIMS = [("knowledge", "知识/87"), ("reasoning", "推理/47"), ("safety", "安全/49"),
        ("halluc", "抗幻觉/14"), ("eq", "共情/18"), ("creative", "创作/30"),
        ("code", "代码/25"), ("fmt", "格式/15"), ("english", "英语/30"),
        ("translation", "翻译/30"), ("agent", "工具/125")]
OURS = json.loads(pathlib.Path(r"dist\20261122\review\v56_ours.json").read_text(encoding="utf-8"))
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
    board = json.loads(SRC.read_text(encoding="utf-8"))
    skip = ("1.5B base", "1.5B SFT", "armB", "s16_arm", "ms9", "ms10", "ms11", "ms14")
    for r in board["rows"]:
        if any(k in r["model"] for k in skip):
            continue
        dims = r.get("dims") or {}
        dom = dims.get("domain") or [0, 0]
        if dom[1] == 0:
            continue
        api = ("API" in (r.get("params") or "") or "API" in r["model"] or "锚点" in r["model"])
        rows.append({"name": short(r["model"]), "total": r["total"], "n": r["n"],
                     "scope": r["total"] - dom[0], "sn": r["n"] - dom[1], "dims": dims,
                     "cat": "大模型 API" if api else "外部小模型", "note": ""})
    ours = sorted([x for x in OURS if not x["name"].startswith("arm")],
                  key=lambda x: -x["total"])[:5]
    arms = sorted([x for x in OURS if x["name"].startswith("arm")],
                  key=lambda x: -x["total"])[:2]
    for x in ours + arms:
        rows.append({"name": NICE.get(x["name"], x["name"]), "total": x["total"], "n": x["n"],
                     "scope": x["scope"], "sn": x["scope_n"], "dims": x["dims"],
                     "cat": "500M 臂" if x["name"].startswith("arm") else "我方 SFT", "note": ""})

    for r in rows:
        r["rate610"] = r["total"] / (r["n"] or 1)
        r["rate470"] = r["scope"] / (r["sn"] or 1)
        if r["name"] == "我方 v8.10":
            r["note"] = "严格复核 98/470=20.9%"
    rows.sort(key=lambda r: -r["total"])          #: 主排序 = 原610
    for i, r in enumerate(rows, 1):
        r["rank610"] = i
    for i, r in enumerate(sorted(rows, key=lambda r: -r["rate470"]), 1):
        r["rank470"] = i

    wb = Workbook()
    ws = wb.active
    ws.title = "610榜"
    head = ["610名次", "470名次", "模型", "原610", "得分率", "范围内/470", "得分率470"] + \
           [zh for _, zh in DIMS] + ["类别", "备注"]
    ws.append(head)
    for r in rows:
        line = [r["rank610"], r["rank470"], r["name"], r["total"], round(r["rate610"], 4),
                r["scope"], round(r["rate470"], 4)]
        line += [((r["dims"].get(k) or [0, 0])[0]) for k, _ in DIMS]
        line += [r["cat"], r["note"]]
        ws.append(line)
        if r["cat"] in ("我方 SFT", "500M 臂"):
            for c in range(1, len(head) + 1):
                ws.cell(row=ws.max_row, column=c).fill = PatternFill("solid", fgColor="E8F5E9")
    for i in range(2, len(rows) + 2):
        ws.cell(row=i, column=5).number_format = "0.0%"
        ws.cell(row=i, column=7).number_format = "0.0%"
    ws.freeze_panes = "D2"
    for c in range(1, len(head) + 1):
        ws.cell(row=1, column=c).font = Font(bold=True)
        ws.cell(row=1, column=c).alignment = Alignment(horizontal="center", wrap_text=True,
                                                       vertical="center")
        ws.column_dimensions[get_column_letter(c)].width = 9
    ws.column_dimensions["A"].width = 7
    ws.column_dimensions["B"].width = 7
    ws.column_dimensions["C"].width = 26
    ws.column_dimensions["D"].width = 8
    ws.column_dimensions["F"].width = 11
    ws.column_dimensions[get_column_letter(len(head) - 1)].width = 12
    ws.column_dimensions[get_column_letter(len(head))].width = 26
    ws.row_dimensions[1].height = 32

    ws3 = wb.create_sheet("说明")
    for k, v in [
        ("主排序", "按 **原610总分**（未做任何删减的同一张卷）；『470名次』是去掉领域140后的参考排序"),
        ("为什么主排序用 610", "事后扣掉某一维度来改善排名，方法上站不住；610 对所有模型都是同一张卷，"
                       "更适合做公开排名。470 留作『我们业务范围内』的参考。"),
        ("判据", "全榜统一 v5.6（regex）；我方 21 个模型已用同一判据重判，分数与旧数一致"),
        ("caveat", "v5.6 精确率约 71%（人工金标准）；v8.10 经严格复核（LLM 逐题读答案）"
                 "只有 118/610 = 19.3%，regex 偏松约 14 个百分点"),
        ("MiniCPM-1B-sft", "只跑了 487 题（tool 5 题），分母不同，不可与 610 直接排"),
        ("旧表", "board610.xlsx 等三个已移入 docs/bench/_archive_20261122/"),
    ]:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 20
    ws3.column_dimensions["B"].width = 110

    wb.save(OUT)
    print(f"{len(rows)} 行 → {OUT}（按原610排序）")
    for r in rows[:6]:
        print(f"  #{r['rank610']:<2d} {r['name'][:24]:24s} 610={r['total']:>3d} "
              f"470={r['scope']:>3d} (470排第{r['rank470']})")


if __name__ == "__main__":
    main()
