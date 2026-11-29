# -*- coding: utf-8 -*-
"""把 002 线补测的 021 臂 + Qwen LoRA 分数写进 SFT 账本（仓库 + 桌面）。"""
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

# (臂, 基座, 数据, 610规则, 12维k/r/s/h/eq/cr/code/fmt/en/tr/agent/domain, 备注, 下一步)
NEW = [
    ("002补测·xiangyu-indoss-b100-2ep", "base100p", "象屿 73,213 ×2（4,594 步）", 231,
     (44, 16, 27, 1, 9, 13, 14, 5, 17, 12, 27, 46),
     "我们同尺管线：规则231 / 语义251（他脚本口径 610 未测；104题 6/104）",
     "×2 遍样本；对比 v2facts ×4 遍"),
    ("002补测·domain-v2facts-4ep", "base100p", "73,432（含213定向事实）×4（9,188步）", 237,
     (46, 17, 28, 2, 14, 12, 13, 3, 15, 13, 29, 45),
     "我们同尺管线：规则237 / 语义262；他脚本口径 235 → 交叉验证一致（差2）",
     "×4 遍在 610 上比 ×2 高约 +11 语义，边际收益小"),
    ("candidate021-b100-lr2.5e-6", "base100p", "51,024 综合（知识/代码/工具/聊天/安全/领域，2,200步）", 213,
     (47, 13, 4, 1, 11, 13, 14, 4, 18, 18, 29, 41),
     "规则213 / 语义237；覆盖全 ≠ 高分：init 是上限（299 臂是 balance-tool + 700步 repair）",
     "负结果：021 上无 balance-tool 级 init，等 002 回来"),
    ("candidate021v2-repair-b100-lr1e-6", "domain-v2facts-4ep (262)", "tool/safety/chat 等权 5,400（api_gen），700步 lr1e-6", 221,
     (40, 17, 22, 1, 14, 10, 15, 5, 14, 16, 27, 40),
     "规则221 / 语义254（init 262 → 254，repair 把 safety 4→22 但 domain/knowledge 掉）；仍 <299",
     "负结果：021 上缺 balance-tool 级 init；等 002 回来再补"),
    ("candidate-v3-b100-lr5e-7", "tool-safety-repair (299)", "工具2000/知识1200/代码1200/领域800/安全600/聊天200，900步", 264,
     (48, 16, 27, 2, 17, 9, 21, 3, 17, 17, 39, 48),
     "规则264 / 语义285（比 init 299 低 14：safety 34→27、domain 53→48；tool 38→39）",
     "负结果：299 是局部最优，继续 SFT 只可能拿安全/领域去换工具"),
    ("qwen2.5-1.5b-lora", "Qwen2.5-1.5B-Instruct", "73k 象屿 + 8k replay，LoRA r16 lr1e-4（9,180步）", 378,
     (69, 23, 48, 2, 15, 9, 22, 4, 19, 19, 44, 104),
     "同尺管线：规则378 / 语义425；三档 rel22/误伤3/irr 3%（数据里无拒答样本）",
     "外部底座对照：比自研1.5B(305)高 120 分"),
    ("qwen2.5-7b-lora", "Qwen2.5-7B-Instruct", "73k 象屿 + 8k replay，LoRA r16（9,180步）", 344,
     (64, 26, 45, 5, 3, 2, 21, 2, 14, 2, 60, 100),
     "同尺管线：规则344 / 语义415；三档 rel12/误伤9/irr 7%；610 用 max_new=128（略保守）",
     "规模对照：比 Qwen1.5B LoRA 低 81 语义（base 更强但 adapter 收益低）"),
    ("qwen2.5-7b-lora+abstain-mix", "Qwen2.5-7B-Instruct", "2k 领域 + abstain 多模板 2,691 + replay 1,500（1,000步）", 287,
     (38, 23, 27, 7, 0, 6, 23, 0, 16, 14, 43, 90),
     "规则287 / 语义364（−12%）；三档 rel26/误伤3/irr 25% → 行为学得会，但知识64→38、安全45→27",
     "规模越大对齐税越低但未消失；产品走系统层闸门"),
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
            rows.append(([arm, base, data, total, *dims, why, nxt], "E2EFDA"))
            added += 1
        rows.sort(key=lambda it: -(it[0][3] if isinstance(it[0][3], (int, float)) else 0))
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
        ws.cell(1, 1).value = "SFT 版本阶梯 · 基座 / 数据（更新 2026-11-29 09:20）"
        wb.save(src)
        print(src, "added", added, "rows", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
