# -*- coding: utf-8 -*-
"""维护 SFT 版本阶梯账本（Excel，2026-11-25 起）。

数据源（都在仓库里，可复算）：
  · docs/_archive-610-20261123/dist/20261123/rescore_suites_1123.json  —— 历史 18 臂的 12 维（修订答案键）
  · .cache/_plot_full5.py 里的 SPEC / DATA / NEXT                          —— 每臂的基座/数据量/归因/改进
  · .cache/board_v11_partial.json                                        —— V11 三个臂（93% 基座，可复现口径）
  · docs/sft/交付臂计划-20261126.md                                       —— 明天 100% 六臂的计划（留空待填）

产出两个位置（同一份内容）：
  docs/sft/SFT版本记账-20261125.xlsx（仓库，权威）
  C:/Users/夜神月GSK/Desktop/SFT版本阶梯-20261125.xlsx（桌面，方便直接看）

用法：python ops/sft/_build_sft_ledger.py
"""
from __future__ import annotations

import ast
import json
import pathlib
import shutil

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = pathlib.Path(__file__).resolve().parents[2]
DIMS = [("knowledge", "知识", 87), ("reasoning", "推理", 47), ("safety", "安全", 49),
        ("halluc", "幻觉", 14), ("eq", "共情", 18), ("creative", "创作", 30),
        ("code", "代码", 25), ("fmt", "格式", 15), ("english", "英语", 30),
        ("translation", "翻译", 30), ("agent", "工具", 125), ("domain", "领域", 140)]
ORDER = ["v4", "v4plus", "v5", "v6", "v6b", "v6d", "v6d_50", "v7b", "v8.3", "v8.3+补课",
         "v8.4(60%)", "v8.8(60%)", "v8.9", "v8.10", "v8.12", "v8.13", "v8.14", "v8.15"]
HDR_FILL = PatternFill("solid", fgColor="1F4E79")
SUB_FILL = PatternFill("solid", fgColor="EAF3FB")
BAND_FILL = PatternFill("solid", fgColor="F7F9FC")
PLAN_FILL = PatternFill("solid", fgColor="FFF2CC")
THIN = Side(style="thin", color="D9D9D9")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)


def grab_ladder() -> dict:
    src = (ROOT / ".cache/_plot_full5.py").read_text(encoding="utf-8")

    def one(name):
        i = src.find(name + " = {")
        start = src.find("{", i)
        depth = 0
        for j in range(start, len(src)):
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
                if depth == 0:
                    return ast.literal_eval(src[start:j + 1])
        raise ValueError(name)

    return {"SPEC": one("SPEC"), "DATA": one("DATA"), "NEXT": one("NEXT"), "REV": one("REV")}


def ratio_fill(v: int, n: int) -> PatternFill:
    r = v / max(1, n)
    if r >= 0.6:
        return PatternFill("solid", fgColor="C6EFCE")
    if r >= 0.45:
        return PatternFill("solid", fgColor="E2EFDA")
    if r >= 0.3:
        return PatternFill("solid", fgColor="FFF2CC")
    return PatternFill("solid", fgColor="FCE4D6")


def main() -> int:
    meta = grab_ladder()
    res = json.loads((ROOT / "docs/_archive-610-20261123/dist/20261123/rescore_suites_1123.json")
                     .read_text(encoding="utf-8"))
    byk = {r["name"]: r for r in res}
    #: 历史榜（v5.6+patch，答案键修订前的板）里还有 V9 等臂：用它的 total 当「原口径」
    board_hist = {}
    try:
        bh = json.loads((ROOT / "docs/bench/board610.json").read_text(encoding="utf-8"))
        for r in bh["rows"]:
            board_hist[str(r["model"])] = int(r["total"])
    except Exception:  # noqa: BLE001
        pass
    v11 = json.loads((ROOT / ".cache/board_v11_partial.json").read_text(encoding="utf-8"))

    #: 复算口径：同一判据重判（judge_v5+patch，code 执行），来自 board_v11_partial.json
    META = {
        "v8.15": ("86.6%", "329,933×2", "历史数据复算（与左列不同判据口径）"),
        "V9": ("83.3%", "293,522×2", "V9 数据复算"),
        "V10": ("86.6%", "344,413×2", "v8_15+补课数据复算"),
        "V11-small": ("93% (step 170k)", "39,259×2", "V11 数据（说话为主）"),
        "V11-large": ("93% (step 170k)", "64,017×2", "V11 + 20k 技术块"),
        "V11-v2": ("93% (step 170k)", "86,817×2", "V11 + 工具单调用 + 书信口语题面"),
    }
    canon = {"v815": "v8.15"}
    recalc = {}
    for nm, d in v11.items():
        recalc[canon.get(nm, nm)] = {"total": int(d["total"]),
                                     "dims": {k: v["ok"] for k, v in d["dims"].items()},
                                     "partial": d.get("partial_total")}
    rows = []
    seen = set()
    for nm in ORDER:
        r = byk.get(meta["REV"].get(nm))
        if r:
            rows.append({"arm": nm, "base": meta["SPEC"][nm][0], "data": meta["SPEC"][nm][1],
                         "total": int(r["total"]),
                         "dims": {k: v[0] for k, v in (r.get("dims") or {}).items()},
                         "why": meta["DATA"].get(nm, ""), "next": meta["NEXT"].get(nm, ""),
                         "tag": "1.5B 历史臂（原口径）", "recalc": None})
            seen.add(nm)
    for nm, rc in recalc.items():
        if nm in seen:
            for row in rows:
                if row["arm"] == nm:
                    row["recalc"] = rc["total"]
            continue
        base, data, why = META.get(nm, ("?", "", ""))
        old = board_hist.get(nm)
        rows.append({"arm": nm, "base": base, "data": data,
                     "total": old if old else rc["total"],
                     "dims": rc["dims"], "why": why, "next": "",
                     "tag": f"复算（原口径 {old}）" if old else "复算（可复现口径）",
                     "recalc": rc["total"]})
    rows.sort(key=lambda x: -x["total"])

    wb = Workbook()
    ws = wb.active
    ws.title = "阶梯总表"
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=4 + len(DIMS) + 3)
    ws["A1"] = "SFT 版本阶梯 · 基座 / 数据量 / 12 项（通过题数）/ 归因 / 改进   —   2026-11-25 维护版"
    ws["A1"].font = Font(bold=True, size=13)
    headers = ["臂", "基座", "数据量/遍数", "610（原口径）", "610（复算）"] + [f"{cn}/{n}" for _, cn, n in DIMS] + ["为什么是这个分", "改进思路", "口径"]
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=2, column=j, value=h)
        c.fill = HDR_FILL
        c.font = Font(bold=True, color="FFFFFF")
        c.alignment = CENTER
        c.border = BORDER
    for i, r in enumerate(rows, 3):
        vals = [r["arm"], r["base"], r["data"], r["total"], r.get("recalc") or "—"] + \
               [r["dims"].get(k, "—") for k, _, _ in DIMS] + [r["why"], r["next"], r["tag"]]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.border = BORDER
            c.alignment = LEFT if j >= 6 + len(DIMS) else CENTER
            if j == 4:
                c.font = Font(bold=True)
            if 6 <= j < 6 + len(DIMS):
                k, _, n = DIMS[j - 6]
                if isinstance(v, int):
                    c.fill = ratio_fill(v, n)
        if r["tag"].startswith("复算") or r["tag"].startswith("V11"):
            for j in range(1, len(headers) + 1):
                if ws.cell(row=i, column=j).fill.fgColor.rgb in ("00000000", None):
                    ws.cell(row=i, column=j).fill = SUB_FILL
    # 计划行（100% 基座，待填）
    plan = [("（100%）d1", "100%", "d2c 基线 + mix", "待跑"),
            ("（100%）d2", "100%", "d2c 基线 对照", "待跑"),
            ("（100%）d3", "100%", "d3c（+领域/新工具/翻译/书信） + mix", "待跑"),
            ("（100%）d4", "100%", "d3c 对照", "待跑"),
            ("（100%）d5", "100%", "d4c（+安全/逻辑cot/通识） + mix", "待跑"),
            ("（100%）d6", "100%", "d4c 对照", "待跑"),
            ("（100%）d7", "100%", "d5c（+抗幻觉/科学机制） + mix", "待跑"),
            ("（100%）d8", "100%", "d5c 对照", "待跑")]
    for i, (arm, base, data, st) in enumerate(plan, len(rows) + 3):
        ws.cell(row=i, column=1, value=arm).border = BORDER
        ws.cell(row=i, column=2, value=base).border = BORDER
        ws.cell(row=i, column=3, value=data).border = BORDER
        ws.cell(row=i, column=4, value=st).border = BORDER
        for j in range(1, len(headers) + 1):
            c = ws.cell(row=i, column=j)
            c.fill = PLAN_FILL
            c.border = BORDER
            c.alignment = LEFT if j >= 6 + len(DIMS) else CENTER
    widths = [12, 14, 22, 10, 10] + [8] * len(DIMS) + [44, 16, 22]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "F3"
    ws.row_dimensions[1].height = 24
    ws.row_dimensions[2].height = 30

    # 规律页
    ws2 = wb.create_sheet("规律与预测")
    ws2["A1"] = "十条已证规律（详见 docs/sft/SFT历史实验复盘-20261125.md）"
    ws2["A1"].font = Font(bold=True, size=12)
    rules = [
        ("1", "基座决定安全/知识地板", "v4 换基座 50→56.7%：safety 4→18、knowledge +4，数据没动"),
        ("2", "SFT 量级门槛 1.5k/65k/200k", "500M 文档：1.5k 改口音、65k 起有能力、200k 才有知识面"),
        ("3", "1 遍欠拟合，2 遍是主区间", "v6/v6b 1 遍 knowledge 31/34；v8.14 3 遍没赢 v8.15 2 遍"),
        ("4", "动哪维加专属块 ≥5k", "工具+14k→38→57；eq_safety→17/18；领域块→48"),
        ("5", "加量必稀释弱项", "v5/v8.12 工具掉到 19–28；v8.10 英语拉满→工具 28"),
        ("6", "说话/人设块 ≤15–20%", "500M 12% 已偏高；v8.13 缺寒暄→eq 10、v8.8 文书块→eq 8"),
        ("7", "安全要讲理式，不是窄拒答", "v8.3 窄→safety 5/49；v7b 干净集→21/49"),
        ("8", "代码靠执行样本", "v7b 无代码块→3/25；v8.9 HTML 挤掉 code_exec→3/25"),
        ("9", "英语靠权重、翻译靠平行对", "v4 英语 4.3k×5→24/30；v8.14 翻译 14/30"),
        ("10", "强基座会覆盖 SFT 行为", "v3→v4 eq 15→10、agent 49→43（多塞字段）"),
    ]
    ws2.append(["#", "规律", "证据"])
    for c in ws2[2]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="EAF3FB")
    for r in rules:
        ws2.append(list(r))
    ws2.append([])
    ws2.append(["", "明天 100% 六臂预测（严格分；610 全卷 95% 波动约 ±20，区间按噪声放宽）", ""])
    ws2.append(["", "d1/d2 delivery2", "240–252（eq 回 70–100%）"])
    ws2.append(["", "d3/d4 delivery3", "245–256（domain +2~5、tool +2~4）"])
    ws2.append(["", "d5/d6 delivery4", "250–262（safety +4~8、knowledge +2~4）"])
    ws2.column_dimensions["A"].width = 6
    ws2.column_dimensions["B"].width = 34
    ws2.column_dimensions["C"].width = 80
    for row in ws2.iter_rows(min_row=3, max_row=ws2.max_row):
        for c in row:
            c.alignment = LEFT

    # 说明页
    ws3 = wb.create_sheet("说明")
    for i, line in enumerate([
        "维护方式：python ops/sft/_build_sft_ledger.py（读到 rescore/V11 分数后重跑即可）",
        "判据：v5.6+patch+key1123b（规则判据；code 维执行）。历史 18 臂来自 2026-11-23 修订答案键；",
        "V11 三臂来自可复现口径（board_v11_partial.json，严格分 + 部分分）",
        "分母：知识/87 推理/47 安全/49 幻觉/14 共情/18 创作/30 代码/25 格式/15 英语/30 翻译/30 工具/125 领域/140",
        "610 全卷 95% 波动约 ±20 分，±2 分不构成证据（见 docs/bench/judge-reliability-20261124.md）",
    ], 1):
        ws3.cell(row=i, column=1, value=line)
    ws3.column_dimensions["A"].width = 120

    out = ROOT / "docs/sft/SFT版本记账-20261125.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print("saved", out)
    desktop = pathlib.Path.home() / "Desktop" / "SFT版本阶梯-20261125.xlsx"
    try:
        shutil.copyfile(out, desktop)
        print("copied to", desktop)
    except Exception as ex:  # noqa: BLE001
        print("desktop copy skipped:", ex)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
