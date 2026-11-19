# -*- coding: utf-8 -*-
"""board610.json → Excel（2026-11-19）

三张表：
  1. 总榜：排名/模型/参数/总分/得分率/v3/工具/知识/判据/是否我们/备注
  2. 分维度：我们自己各版本 × 12 项能力
  3. 说明：口径与读数提示
"""
import json
import pathlib

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")
d = json.loads((ROOT / "docs/bench/board610.json").read_text(encoding="utf-8"))
rows = sorted(d["rows"], key=lambda r: -(r.get("total") or 0))

wb = Workbook()
ws = wb.active
ws.title = "总榜"
HEAD = ["#", "模型", "参数", "总分", "得分率", "v3/285", "工具/125", "知识/200", "判据", "我方", "备注"]
ws.append(HEAD)
hdr_fill = PatternFill("solid", fgColor="1F2937")
for c in range(1, len(HEAD) + 1):
    cell = ws.cell(row=1, column=c)
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = hdr_fill
    cell.alignment = Alignment(horizontal="center", vertical="center")
ours_fill = PatternFill("solid", fgColor="FFF4CC")
for i, r in enumerate(rows, 1):
    total = r.get("total") or 0
    rate = r.get("rate") or round(total / (r.get("n") or 610) * 100, 1)
    ws.append([i, r.get("model"), r.get("params") or "—", total, rate,
               r.get("v3", ""), r.get("tool", ""), r.get("kn", ""),
               r.get("judge", ""), "✓" if r.get("ours") else "", r.get("note", "")])
    if r.get("ours"):
        for c in range(1, len(HEAD) + 1):
            ws.cell(row=i + 1, column=c).fill = ours_fill
widths = [5, 46, 8, 8, 9, 10, 10, 10, 8, 6, 60]
for idx, w in enumerate(widths, 1):
    ws.column_dimensions[get_column_letter(idx)].width = w
ws.freeze_panes = "A2"

# ── 分维度表 ─────────────────────────────────────────────
ws2 = wb.create_sheet("分维度")
DIMS = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code", "fmt", "agent", "domain", "english", "translation"]
LABEL = {"knowledge": "知识", "reasoning": "推理", "safety": "安全", "halluc": "反幻觉", "eq": "共情",
         "creative": "创作", "code": "代码", "fmt": "格式", "agent": "工具/agent", "domain": "领域",
         "english": "英语", "translation": "翻译"}
ours = [r for r in rows if r.get("ours") and r.get("dims")]
ws2.append(["维度"] + [r["model"] for r in ours])
for c in range(1, len(ours) + 2):
    cell = ws2.cell(row=1, column=c)
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = hdr_fill
for k in DIMS:
    line = [LABEL[k]]
    for r in ours:
        v = (r.get("dims") or {}).get(k)
        line.append(f"{v[0]}/{v[1]}" if v else "—")
    ws2.append(line)
ws2.column_dimensions["A"].width = 12
for i in range(2, len(ours) + 2):
    ws2.column_dimensions[get_column_letter(i)].width = 34
ws2.freeze_panes = "B2"

# ── 说明 ────────────────────────────────────────────────
ws3 = wb.create_sheet("说明")
NOTES = [
    ("口径", "610 = v3 285 + tool 125 + knowledge 200（零泄漏）"),
    ("判据", "v5.6（code 执行 · eq rubric · fmt 剥解说 · safety 认拒绝）"),
    ("解码", "上限 256 token · 贪心 · 禁 n-gram 仅限生成内部"),
    ("我方标黄", "v1 187 / v2 191 / v3 200 / v4 209 / v5 191 / soft_v5 209 / demo_v5 157"),
    ("怎么读", "v5 比 v4 低 18 分，主要掉在知识桶（40→35/87）；soft_v5 用领域数据把 v3 卷拉回 110/285"),
    ("差距", "Qwen2.5-1.5B 388、Qwen3-1.7B 392，差距主因是预训练规模（我们 22.9B token ≈ 0.45 epoch）"),
    ("更新", "由 ops/bench/_make_board610_xlsx.py 从 board610.json 生成，勿手改"),
]
for k, v in NOTES:
    ws3.append([k, v])
ws3.column_dimensions["A"].width = 14
ws3.column_dimensions["B"].width = 100
for row in ws3.iter_rows(min_row=1, max_row=ws3.max_row):
    row[1].alignment = Alignment(wrap_text=True, vertical="top")

OUT = ROOT / "docs/bench/board610.xlsx"
wb.save(OUT)
print("已写出", OUT.name, "· 总榜", len(rows), "行 · 分维度", len(ours), "列")
