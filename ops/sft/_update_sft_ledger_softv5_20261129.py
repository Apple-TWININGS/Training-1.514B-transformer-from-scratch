# -*- coding: utf-8 -*-
"""把 soft_v5 / soft_v5_patch 两行写进 SFT 版本阶梯（仓库 + 桌面 xlsx）。

用法：python ops/sft/_update_sft_ledger_softv5_20261129.py
"""
from __future__ import annotations

import pathlib

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPO = ROOT / "docs/sft/SFT版本记账-20261125.xlsx"
DESK = pathlib.Path(r"C:\Users\夜神月GSK\Desktop\SFT版本阶梯-20261125.xlsx")

THIN = Side(style="thin", color="D9D9D9")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)

NEW = [
    ("soft_v5（demo_soft_v5）", "56.7%", "v4 配方 + 领域增强（约 220k ×1）", 209,
     (35, 16, 26, 0, 10, 12, 8, 3, 14, 7, 47, 31),
     "历史最强老臂之一：工具 47/125、知识 35/87；旧判据 v5.6", "已被新线（chatfix/305）取代，留作存档"),
    ("soft_v5_patch", "56.7%", "soft_v5 + chat_patch 1,000 步（口语补课）", 190,
     (28, 16, 15, 1, 9, 11, 17, 6, 13, 14, 32, 28),
     "口语补丁：人设更稳，但规则 190 / 语义 203；知识 28、安全 15（比 soft_v5 掉）",
     "口语补丁会伤知识/安全；只适合当角色扮演对话臂"),
]


def main() -> int:
    for src in (REPO, DESK):
        if not src.exists():
            print("MISSING", src)
            continue
        wb = openpyxl.load_workbook(src)
        ws = wb["阶梯总表"]
        hdr = None
        for r in range(1, 10):
            if ws.cell(r, 1).value == "臂":
                hdr = r
                break
        assert hdr
        existing = {str(ws.cell(r, 1).value) for r in range(hdr + 1, ws.max_row + 1)}
        rows = []
        # 收集现有数据行（值 + 填充色）
        for r in range(hdr + 1, ws.max_row + 1):
            vals = [ws.cell(r, c).value for c in range(1, 19)]
            if not vals[0]:
                continue
            fill = None
            try:
                fg = ws.cell(r, 1).fill.fgColor.rgb
                if fg and fg not in ("00000000",):
                    fill = fg[2:] if len(fg) == 8 else fg
            except Exception:
                pass
            rows.append((vals, fill))
        added = 0
        for arm, base, data, total, dims, why, nxt in NEW:
            if arm in existing:
                continue
            rows.append(([arm, base, data, total, *dims, why, nxt], "FFF2CC"))
            added += 1
        # 按 610 列（D）降序
        def key(item):
            try:
                return -int(item[0][3])
            except Exception:
                return 0
        rows.sort(key=key)
        for i, (vals, fill) in enumerate(rows):
            r = hdr + 1 + i
            for c, v in enumerate(vals, 1):
                cell = ws.cell(r, c, v)
                cell.border = BORDER
                cell.font = Font(name="Microsoft YaHei", size=9)
                cell.alignment = CENTER if c <= 15 else LEFT
                if fill:
                    cell.fill = PatternFill("solid", fgColor=fill)
        for r in range(hdr + 1 + len(rows), ws.max_row + 1):
            for c in range(1, 19):
                ws.cell(r, c).value = None
        ws.cell(1, 1).value = "SFT 版本阶梯 · 基座 / 数据（更新 2026-11-29 03:30）"
        wb.save(src)
        print(src, "added", added, "rows", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
