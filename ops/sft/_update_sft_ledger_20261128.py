# -*- coding: utf-8 -*-
"""把 11-28 的新臂追加进 SFT 版本阶梯（仓库 + 桌面两份 xlsx）。

用法：python ops/sft/_update_sft_ledger_20261128.py
"""
from __future__ import annotations

import pathlib
import shutil

import openpyxl
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

ROOT = pathlib.Path(__file__).resolve().parents[2]
REPO = ROOT / "docs/sft/SFT版本记账-20261125.xlsx"
DESK = pathlib.Path(r"C:\Users\夜神月GSK\Desktop\SFT版本阶梯-20261125.xlsx")

THIN = Side(style="thin", color="D9D9D9")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
FILL = {"ours": "FFF2CC", "best": "C6EFCE", "bad": "FCE4D6"}

# 臂, 基座, 数据, 规则 610, 12 维, 语义总, 为什么, 改进思路, 颜色
NEW = [
    ("safety-boost-b100", "100% (base100p)", "safety 5,966 ×1（187 步续训）", 282,
     (50, 17, 36, 2, 18, 11, 22, 3, 18, 21, 32, 52), 305,
     "从 legal 304 续训；safety 31→36、eq 16→18；知识 53→50", "当前最佳单臂；作为融合/平衡起点", "best"),
    ("legal-boost-b100", "100% (base100p)", "法务 37,964 ×1（1,191 步续训）", 284,
     (53, 18, 31, 2, 16, 11, 23, 3, 18, 23, 35, 51), 304,
     "从 302 融合臂续训；知识 53、翻译 23；eq 17→16", "法务/合规专项，兼作安全起点", "ours"),
    ("soup-chatfix-cs-6535", "两臂融合", "0.65×chatfix + 0.35×clean-safe", 278,
     (49, 17, 32, 2, 17, 10, 22, 3, 18, 21, 36, 51), 304,
     "融合平台起点；safety 32、tool 36", "与 0.7/0.75 同平台，取一即可", "ours"),
    ("soup-chatfix-cs-7030", "两臂融合", "0.7×chatfix + 0.3×clean-safe", 278,
     (51, 17, 31, 1, 17, 11, 22, 3, 18, 21, 35, 51), 302,
     "融合平台；跨 0.65–0.75 语义 302–304", "融合只适合同源近邻；0.5 崩到 267", "ours"),
    ("honest-v2-b100", "100% (safety 305 起)", "unknown 1,359 ×1（80 步续训）", 277,
     (51, 15, 32, 1, 18, 11, 22, 3, 18, 21, 33, 52), 303,
     "291 条真『不知道』+虚构识别+知识纠正；halluc 仍 1/14", "小剂量续训救不了幻觉；需整臂重训或更大剂量", "bad"),
    ("honest-fix-b100", "100% (safety 305 起)", "honest/refusal + 虚构模板 3,654 ×1", 279,
     (49, 16, 40, 2, 16, 10, 22, 3, 18, 21, 34, 48), 302,
     "safety 35→40（全队最高），halluc 2→2", "安全有效、幻觉无效；拆分目标", "ours"),
    ("chatfix-mix-b100", "100% (base100p)", "chatfix 122,668 ×1", 273,
     (50, 17, 26, 1, 16, 12, 22, 3, 20, 20, 34, 52), 295,
     "身份/口语/EQ 修复 + v4 强项块；english 20", "d4c 主线里 tool 只有 32–36", "ours"),
    ("tool-fix-b100", "100% (safety 305 起)", "工具 8,578 ×1（269 步续训）", 272,
     (50, 16, 33, 1, 18, 9, 21, 2, 18, 18, 35, 51), 293,
     "tool 32→35；失败在选错工具/参数不全", "续训剂量不够；需整臂 + 同分布工具数据", "bad"),
    ("repair-boost-b100", "100% (legal 304 起)", "工具/诚实/格式/COT 13,500 ×1", 271,
     (51, 16, 35, 1, 18, 10, 18, 2, 20, 17, 34, 49), 293,
     "多目标混一臂互相稀释；code 22→18", "一次只动一个变量", "bad"),
    ("toolcot-v2-b100", "100% (base100p)", "工具/COT 170,962 ×1（10,000 步）", 246,
     (51, 14, 10, 2, 16, 9, 21, 3, 17, 18, 38, 47), 266,
     "tool 32→38（+6 最佳）但 safety 35→10", "大改分布冲掉安全；平衡臂要补 safety 块", "bad"),
    ("8k-sft-v2-b8k", "8K (theta 500k)", "chatfix 122,668 ×1（7,697 步）", 230,
     (47, 15, 12, 1, 14, 14, 20, 3, 11, 16, 36, 41), 256,
     "needle8k 10→20/30、contract 19→29/30；短上下文/安全掉", "theta/seq 错配；改 theta100k 或用 8K 序列 SFT", "bad"),
]

RULES = [
    ("11", "低 lr 续训补丁：安全/知识有效，幻觉/工具/格式基本无效",
     "legal 304、safety 305（safety 31→36）；honest-fix halluc 不动、tool-fix tool +3"),
    ("12", "大改数据分布（工具/COT 占比↑）会冲掉安全/知识",
     "toolcot-v2 tool 32→38 但 safety 35→10；8K-SFT safety 12"),
    ("13", "工具能力由『同分布工具样本占比』决定，但必须配安全 replay",
     "V4/V9+API 池 tool 32→38；tool 数据 ~17% 时安全崩"),
    ("14", "8K 扩展用 theta 500k + 短序列 SFT 会牺牲短上下文；theta 需与训练序列匹配",
     "needle 20/30、contract 29/30，但 610 256；theta100k 版本在测"),
    ("15", "融合只适合同源近邻（0.65–0.75 平台），跨偏科融合只会中间平庸",
     "cs×chatfix 平台 302–304；0.5 崩到 267；balance-tool×305 融合对照在跑"),
    ("16", "格式约束靠训练教不动，要靠解码期校验（len/行数/禁词）",
     "fmt 长期 2–3/15，续训臂 0 变化"),
]


def main() -> int:
    for src in (REPO, DESK):
        if not src.exists():
            print("MISSING", src)
            continue
        wb = openpyxl.load_workbook(src)
        ws = wb["阶梯总表"]
        # 找表头行
        header_row = None
        for r in range(1, 12):
            if ws.cell(r, 1).value == "臂":
                header_row = r
                break
        assert header_row, "header not found"
        # 下一个空行
        last = header_row
        for r in range(header_row + 1, ws.max_row + 1):
            if ws.cell(r, 1).value:
                last = r
        # 已存在的臂
        existing = {str(ws.cell(r, 1).value) for r in range(header_row + 1, last + 1)}
        row = last + 1
        added = 0
        for arm, base, data, total, dims12, sem, why, next_, kind in NEW:
            if arm in existing:
                continue
            vals = [arm, base, data, total, sem, *dims12, f"{why}；语义 {sem}。", next_]
            for c, v in enumerate(vals, 1):
                cell = ws.cell(row, c, v)
                cell.border = BORDER
                cell.alignment = CENTER if c <= 15 else LEFT
                cell.font = Font(name="Microsoft YaHei", size=9)
                if kind == "best":
                    cell.fill = openpyxl.styles.PatternFill("solid", fgColor="C6EFCE")
                elif kind == "bad":
                    cell.fill = openpyxl.styles.PatternFill("solid", fgColor="FCE4D6")
            row += 1
            added += 1
        # 更新标题行日期
        ws.cell(1, 1).value = "SFT 版本阶梯 · 基座 / 数据（更新 2026-11-28）"
        # 规律页追加
        if "规律与预测" in wb.sheetnames:
            wr = wb["规律与预测"]
            lastr = wr.max_row
            # 找到表头下最后一条
            r = 3
            while wr.cell(r, 1).value not in (None, ""):
                r += 1
            for num, rule, ev in RULES:
                wr.cell(r, 1, num); wr.cell(r, 2, rule); wr.cell(r, 3, ev)
                for c in range(1, 4):
                    wr.cell(r, c).alignment = LEFT
                    wr.cell(r, c).font = Font(name="Microsoft YaHei", size=9)
                r += 1
        # 说明页
        if "说明" in wb.sheetnames:
            wx = wb["说明"]
            wx.cell(wx.max_row + 2, 1,
                    "2026-11-28 更新：新增 11 个 100% 基座臂（法务 304 / 安全 305 / 诚实 302 / 工具 293 / "
                    "toolcot 266 / 8K-SFT 256 等）；判据升级 v5.7（代码维先抽代码块再判）；"
                    "610 列填写『统一语义总分』，分维为规则口径。")
        wb.save(src)
        print(src, "added", added)


if __name__ == "__main__":
    raise SystemExit(main())
