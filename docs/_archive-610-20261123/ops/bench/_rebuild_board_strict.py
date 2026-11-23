# -*- coding: utf-8 -*-
"""由 `board610.json` 直接生成 `board610-v2.xlsx`（含「严判」列）。

与旧版 `_rebuild_board_v9.py` 的区别：**唯一数据源就是 board610.json**，
不再从 `v56_ours.json` 二次拼装，避免两处数字打架。

列：名次 · 模型 · 参数 · 610 · 通过率 · 严判 · 严判率 · 差值 · 12 维 · 类别 · 备注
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

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "docs/bench/board610.json"
OUT = ROOT / "docs/bench/board610-v2.xlsx"

DIMS = [("knowledge", "知识/87"), ("reasoning", "推理/47"), ("safety", "安全/49"),
        ("halluc", "幻觉/14"), ("eq", "共情/18"), ("creative", "创作/30"),
        ("code", "代码/25"), ("fmt", "格式/15"),
        ("agent", "工具/125"), ("domain", "领域/140"),
        ("english", "英文/30"), ("translation", "翻译/30")]


def main() -> int:
    board = json.loads(SRC.read_text(encoding="utf-8"))
    rows = sorted(board["rows"], key=lambda r: -(r.get("total") or 0))

    wb = Workbook()
    ws = wb.active
    ws.title = "610榜"
    head = ["名次", "模型", "参数", "610", "通过率", "严判", "严判率", "差(严判-610)"] + \
           [zh for _, zh in DIMS] + ["类别", "备注"]
    ws.append(head)
    for i, r in enumerate(rows, 1):
        st = r.get("strict")
        line = [i, r["model"], r.get("params", ""), r.get("total"),
                (r.get("rate") or 0) / 100 if r.get("rate") is not None else None,
                st, (r.get("strict_rate") or 0) / 100 if r.get("strict_rate") is not None else None,
                (st - r["total"]) if (st is not None and r.get("total") is not None) else None]
        dims = r.get("dims") or {}
        line += [(dims.get(k) or [None, None])[0] for k, _ in DIMS]
        cat = ("大模型 API" if r.get("api") else
               ("我方 SFT" if r.get("ours") else "外部模型"))
        line += [cat, r.get("note", "")]
        ws.append(line)
        if r.get("ours"):
            for c in range(1, len(head) + 1):
                ws.cell(row=ws.max_row, column=c).fill = PatternFill("solid", fgColor="E8F5E9")
    for i in range(2, ws.max_row + 1):
        ws.cell(row=i, column=5).number_format = "0.0%"
        ws.cell(row=i, column=7).number_format = "0.0%"
    ws.freeze_panes = "C2"
    for c in range(1, len(head) + 1):
        ws.cell(row=1, column=c).font = Font(bold=True)
        ws.cell(row=1, column=c).alignment = Alignment(horizontal="center", wrap_text=True,
                                                       vertical="center")
        ws.column_dimensions[get_column_letter(c)].width = 8.5
    for col, w in (("A", 6), ("B", 26), ("C", 8), ("D", 7), ("F", 7), ("G", 8), ("H", 12)):
        ws.column_dimensions[col].width = w
    ws.column_dimensions[get_column_letter(len(head) - 1)].width = 12
    ws.column_dimensions[get_column_letter(len(head))].width = 30
    ws.row_dimensions[1].height = 30

    ws2 = wb.create_sheet("说明")
    st = board.get("_strict") or {}
    notes = [
        ("排序", "按 **610（regex v5.6）** 降序；同一张未删减的卷，所有模型同题同键。"),
        ("两把尺子", "「610」= regex v5.6（可复现、离线、答案键在卷里）；"
                 "「严判」= 同一批答卷交 deepseek-chat 逐题重判（batch 10、温度 0、键 1123、只判内容）。"),
        ("为什么两列差这么多", "对商业 API，严判比 regex **更宽松**（答案键原来要求原词，模型换了说法）；"
                       "对我方自训臂，严判比 regex **更严**（我们的答案命中关键词但没回答问题）。"),
        ("差值列", "「差(严判-610)」正数 = regex 低估了它；负数 = regex 高估了它（我方全为负）。"),
        ("空白", "严判列的空格 = 还没判过，**不用 regex 顶替**。"),
        ("裁判", st.get("judge", "")),
        ("判据", st.get("rubric", "")),
        ("答案键", st.get("keys", "")),
        ("明细", "docs/bench/strict1123.json（每行 Σv 与百分比）；逐题裁决在 dist/20261123/。"),
    ]
    for k, v in notes:
        ws2.append([k, v])
    ws2.column_dimensions["A"].width = 18
    ws2.column_dimensions["B"].width = 118

    wb.save(OUT)
    print(f"✅ {OUT} · {len(rows)} 行 · {OUT.stat().st_size/1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
