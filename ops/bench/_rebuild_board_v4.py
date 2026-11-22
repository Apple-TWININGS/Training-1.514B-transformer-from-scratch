# -*- coding: utf-8 -*-
"""最终榜：从 board610.json 的完整维度明细重算「不含领域」，并执行用户的撤回决定。

底稿：docs/bench/board610.json（38 行，每行带 dims，含 domain [ok,140]，判据 v5.6）
规则：
  · 外部模型（大模型 API + 外部小模型）→ 上榜，口径 = 总分 − 领域，满分 470；
  · **我方 SFT 各版本 + 500M 臂的 regex 分数一律撤回**，不上榜；
  · 只登 v8.10 的严格复核（98/470 = 20.9%），单列一行为准；
  · 缺 domain 明细的行（v5 / demo_v5）跳过。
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
SRC = pathlib.Path(r"docs\bench\board610.json")
DIMS = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code",
        "fmt", "english", "translation", "agent"]

#: 判定一个条目属于哪一类
API_KEYS = ("API", "锚点")
OURS_KEYS = ("1.5B SFT", "1.5B base", "armB", "s16_arm", "ms9", "ms10", "ms11", "ms14")


def classify(model: str, params: str | None) -> str:
    p = (params or "") + model
    if any(k in p for k in OURS_KEYS):
        return "我方"
    if any(k in (params or "") for k in API_KEYS) or "大模型 API" in model:
        return "大模型 API"
    return "外部小模型"


def main() -> None:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    ext, ours = [], []
    for r in d["rows"]:
        dims = r.get("dims") or {}
        dom = dims.get("domain") or [0, 0]
        if dom[1] == 0:
            continue                       #: 没有领域明细（v5 / demo_v5）→ 无法扣，跳过
        item = {"model": r["model"], "total": r["total"], "n": r["n"],
                "dom_ok": dom[0], "dom_n": dom[1], "dims": dims,
                "scope": r["total"] - dom[0], "scope_n": r["n"] - dom[1]}
        item["rate"] = item["scope"] / item["scope_n"] if item["scope_n"] else 0
        (ours if classify(r["model"], r.get("params")) == "我方" else ext).append(item)
    ext.sort(key=lambda x: -x["rate"])

    #: v8.10 严格复核（唯一上榜的我方数字）
    strict = {"scope_ok": 98, "scope_n": 470, "total_ok": 118, "total_n": 610,
              "dom_ok": 20, "dom_n": 140,
              "dims": {"knowledge": [17, 87], "reasoning": [2, 47], "safety": [9, 49],
                       "halluc": [0, 14], "eq": [8, 18], "creative": [1, 30], "code": [11, 25],
                       "fmt": [2, 15], "english": [8, 30], "translation": [13, 30],
                       "agent": [13, 125], "domain": [20, 140]}}

    wb = Workbook()
    ws = wb.active
    ws.title = "总榜-不含领域"
    ws.append(["#", "模型", "范围内得分", "满分", "得分率", "领域(仅参考)", "领域满分",
               "原610", "类别", "判据"])
    i = 0
    for x in ext:
        i += 1
        cat = "大模型 API"
        ws.append([i, x["model"], x["scope"], x["scope_n"], round(x["rate"], 4),
                   x["dom_ok"], x["dom_n"], x["total"], cat, "v5.6"])
    #: 类别修正
    for row in range(2, ws.max_row + 1):
        nm = str(ws.cell(row=row, column=2).value)
        if not any(k in nm for k in ("API", "锚点")) and not nm.split()[0].startswith(("Qwen3-", "Qwen2.5", "Qwen3.5")):
            pass
        ws.cell(row=row, column=9).value = ("大模型 API"
                                            if any(k in nm for k in ("API", "锚点"))
                                            or nm.split("-")[0] in ("gpt", "claude", "kimi",
                                                                    "deepseek", "glm", "gemini",
                                                                    "grok", "qwen3.6")
                                            else "外部小模型")

    i += 1
    ws.append([i, "我方 v8.10（严格复核）", strict["scope_ok"], strict["scope_n"],
               round(strict["scope_ok"] / strict["scope_n"], 4), strict["dom_ok"],
               strict["dom_n"], strict["total_ok"], "我方 SFT", "严格复核（LLM 逐题）"])
    for c in range(1, 11):
        ws.cell(row=ws.max_row, column=c).fill = PatternFill("solid", fgColor="E8F5E9")
        ws.cell(row=ws.max_row, column=c).font = Font(bold=True)

    ws.append([])
    ws.append(["—", "以下我方版本/臂的 regex 分数已按决定撤回（不再上榜）", "", "", "", "", "", "", "", ""])
    ws.append(["—", f"SFT：v1 / v2 / v3 / v4 / soft_v5 / v5 / demo_v5 / v6d / v7b（共 {len(ours)} 项）",
               "待严格复核后重登", "", "", "", "", "", "我方", "regex 已撤回"])
    ws.append(["—", "500M 臂：armB_S16_ms5 / ms9–ms14 / s16_arm8 / s16_arm11 / armB_gen / 1.5B base(50%)",
               "待严格复核后重登", "", "", "", "", "", "我方", "regex 已撤回"])
    ws.freeze_panes = "A2"
    for c in range(1, 11):
        ws.cell(row=1, column=c).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(c)].width = 16
    ws.column_dimensions["A"].width = 5
    ws.column_dimensions["B"].width = 40
    ws.column_dimensions["J"].width = 20

    ws2 = wb.create_sheet("维度-不含领域")
    ws2.append(["维度"] + [x["model"] for x in ext] + ["我方 v8.10（严格）"])
    for dim in DIMS:
        line = [dim]
        for x in ext:
            o, n = (x["dims"].get(dim) or [0, 0])
            line.append(f"{o}/{n}")
        o, n = strict["dims"].get(dim, [0, 0])
        line.append(f"{o}/{n}")
        ws2.append(line)
    ws2.freeze_panes = "B2"
    ws2.column_dimensions["A"].width = 14
    for c in range(2, len(ext) + 3):
        ws2.column_dimensions[get_column_letter(c)].width = 14
        ws2.cell(row=1, column=c).alignment = Alignment(text_rotation=60, horizontal="center")

    ws3 = wb.create_sheet("说明")
    for k, v in [
        ("主分口径", "范围内 = 原610 − 领域140；满分 470"),
        ("领域为何单列", "140 道是工程计价/招标/验收/财务公式/艺术史/古汉语等；我方已按指示删除"
                   "镍铁/象屿/OSS/印尼/海关 等领域数据，属未训练内容"),
        ("deepseek-flash", "总分 532（领域 126/140）→ **范围内 406/470 = 86.4%，全榜第一**；"
                     "数据来自 docs/bench/board610.json 的 dims 明细（判据 v5.6）"),
        ("我方判定", "regex 判据对我方虚高（v8.10：204 → 严格 118/610、去领域 98/470）；"
                 "因此撤回我方全部 regex 分数，只登 v8.10 严格复核"),
        ("v8.10 严格", "范围内 98/470 = 20.9%；原 610 口径 118/610 = 19.3%"),
        ("判据版本", "本表外部模型均为 v5.6；另有一批 v5 的 raw jsonl（分数略低），两套不可混排"),
        ("外部小模型里 n<470 的", "MiniCPM-1B-sft 只跑了 487 题（去领域 347），按实际题数算率"),
        ("旧表", "board610.xlsx 与 20261113 两个 xlsx 已移入 docs/bench/_archive_20261122/"),
    ]:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 20
    ws3.column_dimensions["B"].width = 105

    wb.save(OUT)
    print(f"外部 {len(ext)} 行 + v8.10 严格 1 行 → {OUT}")
    print("\nTop5（不含领域）：")
    for x in ext[:5]:
        print(f"  {x['model'][:34]:34s} {x['scope']}/{x['scope_n']} = {x['rate']:.1%}"
              f"（领域 {x['dom_ok']}/{x['dom_n']}）")
    print(f"\n我方行数（已撤回，仅登记）：{len(ours)}")


if __name__ == "__main__":
    main()
