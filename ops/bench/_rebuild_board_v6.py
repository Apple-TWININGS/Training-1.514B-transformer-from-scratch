# -*- coding: utf-8 -*-
"""把「总榜」和「维度」合并成一张表：一行一个模型，维度直接作为列。

列顺序：排名 · 模型 · 范围内得分/满分 · 得分率 · 知识 · 推理 · 安全 · 抗幻觉 · 共情 ·
        创作 · 代码 · 格式 · 英语 · 翻译 · 工具 · 领域(仅参考) · 原610 · 类别 · 判据
"""
from __future__ import annotations

import json
import pathlib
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
DIMS = [("knowledge", "知识"), ("reasoning", "推理"), ("safety", "安全"),
        ("halluc", "抗幻觉"), ("eq", "共情"), ("creative", "创作"),
        ("code", "代码"), ("fmt", "格式"), ("english", "英语"),
        ("translation", "翻译"), ("agent", "工具"), ("domain", "领域(仅参考)")]

OURS = json.loads(pathlib.Path(r"dist\20261122\review\v56_ours.json").read_text(encoding="utf-8"))
BOARD = json.loads(pathlib.Path(r"docs\bench\board610.json").read_text(encoding="utf-8"))

NICE = {
    "sft_v4": "我方 v4", "v810": "我方 v8.10", "v812": "我方 v8.12", "v89": "我方 v8.9",
    "v83": "我方 v8.3", "v83patch": "我方 v8.3+补课", "v6d": "我方 v6d", "v7b": "我方 v7b",
    "v4plus": "我方 v4plus", "armB_S16_B200k_ms5": "500M 臂 ms5",
    "armB_S16_B200k_ms6": "500M 臂 ms6", "armB_S16_B200k_ms": "500M 臂 ms",
    "armB_S16_B200k_ms7": "500M 臂 ms7", "armB_gen": "500M 臂 gen",
    "armB_pro": "500M 臂 pro", "armB_S12_B500pro": "500M 臂 B500pro",
}


def main() -> None:
    rows = []
    for r in BOARD["rows"]:
        if any(k in r["model"] for k in ("1.5B SFT", "1.5B base", "armB", "s16_arm",
                                         "ms9", "ms10", "ms11", "ms14")):
            continue
        dims = r.get("dims") or {}
        dom = dims.get("domain") or [0, 0]
        if dom[1] == 0:
            continue
        api = ("API" in (r.get("params") or "") or "API" in r["model"] or "锚点" in r["model"])
        rows.append({"name": r["model"], "total": r["total"], "scope": r["total"] - dom[0],
                     "scope_n": r["n"] - dom[1], "dims": dims,
                     "cat": "大模型 API" if api else "外部小模型",
                     "judge": "v5.6", "note": ""})
    for x in OURS:
        name = NICE.get(x["name"], x["name"])
        rows.append({"name": name, "total": x["total"], "scope": x["scope"],
                     "scope_n": x["scope_n"], "dims": x["dims"],
                     "cat": "500M 臂" if x["name"].startswith("arm") else "我方 SFT",
                     "judge": "v5.6", "note": ""})
    for r in rows:
        r["rate"] = r["scope"] / (r["scope_n"] or 1)
        if r["name"] == "我方 v8.10":
            r["note"] = "严格复核 98/470 = 20.9%（610 口径 118/610）"
    rows.sort(key=lambda r: -r["rate"])

    wb = Workbook()
    ws = wb.active
    ws.title = "610榜(含维度)-不含领域"
    head = ["#", "模型", "范围内", "满分", "得分率"] + [zh for _, zh in DIMS] + \
           ["原610", "类别", "判据", "备注"]
    ws.append(head)
    for i, r in enumerate(rows, 1):
        line = [i, r["name"], r["scope"], r["scope_n"], round(r["rate"], 4)]
        for key, _ in DIMS:
            o, n = (r["dims"].get(key) or [0, 0])
            line.append(f"{o}/{n}" if n else "—")
        line += [r["total"], r["cat"], r["judge"], r["note"]]
        ws.append(line)
        if r["cat"] in ("我方 SFT", "500M 臂"):
            for c in range(1, len(head) + 1):
                ws.cell(row=ws.max_row, column=c).fill = PatternFill("solid", fgColor="E8F5E9")

    ws.freeze_panes = "C2"
    for c in range(1, len(head) + 1):
        ws.cell(row=1, column=c).font = Font(bold=True)
        ws.cell(row=1, column=c).alignment = Alignment(horizontal="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(c)].width = 11
    ws.column_dimensions["A"].width = 4
    ws.column_dimensions["B"].width = 30
    ws.column_dimensions["E"].width = 9
    ws.column_dimensions["R"].width = 14
    ws.column_dimensions["S"].width = 12
    ws.column_dimensions["T"].width = 8
    ws.column_dimensions["U"].width = 40
    ws.row_dimensions[1].height = 30

    ws3 = wb.create_sheet("说明")
    for k, v in [
        ("主分口径", "范围内 = 原610 − 领域 140；满分 470"),
        ("判据", "全榜统一 v5.6（research/bench_judge.py 现版），我方 21 个模型已用同一判据重判"),
        ("维度列", "格式为「判对数/题数」；领域列只作参考（我方已删该领域训练数据）"),
        ("v8.10 双数", "v5.6：167/470 = 35.5%；严格复核（LLM 逐题读答案）：98/470 = 20.9%"),
        ("为何扣领域", "140 道是工程计价/招标/验收/财务公式/艺术史/古汉语等；我方按指示删除"
                  "镍铁/象屿/OSS/印尼/海关 等领域数据，属未训练内容"),
        ("旧表", "board610.xlsx 等三个已移入 docs/bench/_archive_20261122/"),
    ]:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 18
    ws3.column_dimensions["B"].width = 110

    wb.save(OUT)
    print(f"合并后 {len(rows)} 行 × {len(head)} 列 → {OUT}")
    print("列：", " · ".join(head))


if __name__ == "__main__":
    main()
