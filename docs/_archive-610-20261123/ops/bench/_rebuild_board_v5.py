# -*- coding: utf-8 -*-
"""把「我方 21 个模型的 v5.6 重判结果」并入榜单，出完整版。

重要更正：重判后我方分数与旧数**完全一致**（v4 209 / v810 204 …）——
说明我方的逐题判定本来就是 v5.6，之前"我方 v5、外部 v5.6 不可比"的说法是错的；
真正版本混杂的只有少数 API raw jsonl。现在全榜同尺。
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
DIMS = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code",
        "fmt", "english", "translation", "agent"]
OURS = json.loads(pathlib.Path(r"dist\20261122\review\v56_ours.json").read_text(encoding="utf-8"))
BOARD = json.loads(pathlib.Path(r"docs\bench\board610.json").read_text(encoding="utf-8"))

OUR_NAMES = {x["name"] for x in OURS}
NICE = {
    "sft_v4": "我方 v4（56.7% 基座）", "v810": "我方 v8.10", "v812": "我方 v8.12",
    "v89": "我方 v8.9", "v83": "我方 v8.3", "v83patch": "我方 v8.3+补课",
    "v6d": "我方 v6d", "v7b": "我方 v7b", "v4plus": "我方 v4plus",
    "armB_S16_B200k_ms5": "500M 臂 ms5", "armB_S16_B200k_ms6": "500M 臂 ms6",
    "armB_S16_B200k_ms": "500M 臂 ms", "armB_S16_B200k_ms7": "500M 臂 ms7",
    "armB_gen": "500M 臂 gen", "armB_pro": "500M 臂 pro", "armB_S12_B500pro": "500M 臂 B500pro",
    "gpt-6-astra": "GPT-6 Astra", "deepseek-v4-pro": "DeepSeek-v4-pro",
    "gemini-3.8-flash": "Gemini-3.8-Flash", "glm-5.3": "GLM-5.3", "grok-4.7": "Grok-4.7",
    "kimi-k3": "Kimi-K3", "claude-opus-5-5": "Claude-Opus-5.5",
    "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B",
}


def main() -> None:
    rows = []
    #: 外部（含 flash）
    for r in BOARD["rows"]:
        if any(k in r["model"] for k in ("1.5B SFT", "1.5B base", "armB", "s16_arm",
                                         "ms9", "ms10", "ms11", "ms14")):
            continue
        dims = r.get("dims") or {}
        dom = dims.get("domain") or [0, 0]
        if dom[1] == 0:
            continue
        scope, sn = r["total"] - dom[0], r["n"] - dom[1]
        api = ("API" in (r.get("params") or "") or "API" in r["model"] or "锚点" in r["model"])
        rows.append({"name": r["model"], "total": r["total"], "n": r["n"], "dom_ok": dom[0],
                     "dom_n": dom[1], "scope": scope, "scope_n": sn,
                     "rate": scope / sn if sn else 0, "cat": "大模型 API" if api else "外部小模型",
                     "dims": dims, "judge": "v5.6", "strict": None})
    #: 我方（v5.6 重判）
    for x in OURS:
        name = NICE.get(x["name"], x["name"])
        cat = "500M 臂" if x["name"].startswith("arm") else "我方 SFT"
        rows.append({"name": name, "total": x["total"], "n": x["n"], "dom_ok": x["dom_ok"],
                     "dom_n": x["dom_n"], "scope": x["scope"], "scope_n": x["scope_n"],
                     "rate": x["scope"] / (x["scope_n"] or 1), "cat": cat,
                     "dims": x["dims"], "judge": "v5.6（本次重判）", "strict": None})
    #: v8.10 的严格复核做备注
    for r in rows:
        if r["name"] == "我方 v8.10":
            r["strict"] = "严格复核 98/470 = 20.9%（610 口径 118/610）"

    rows.sort(key=lambda r: -r["rate"])

    wb = Workbook()
    ws = wb.active
    ws.title = "总榜-不含领域"
    ws.append(["#", "模型", "范围内得分", "满分", "得分率", "领域(仅参考)", "领域满分",
               "原610", "类别", "判据", "备注"])
    for i, r in enumerate(rows, 1):
        ws.append([i, r["name"], r["scope"], r["scope_n"], round(r["rate"], 4),
                   r["dom_ok"], r["dom_n"], r["total"], r["cat"], r["judge"], r["strict"] or ""])
        if r["cat"] in ("我方 SFT", "500M 臂"):
            for c in range(1, 12):
                ws.cell(row=ws.max_row, column=c).fill = PatternFill("solid", fgColor="E8F5E9")
    ws.freeze_panes = "A2"
    for c in range(1, 12):
        ws.cell(row=1, column=c).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(c)].width = 16
    ws.column_dimensions["A"].width = 5
    ws.column_dimensions["B"].width = 32
    ws.column_dimensions["K"].width = 44

    ws2 = wb.create_sheet("维度-不含领域")
    ws2.append(["维度"] + [r["name"] for r in rows])
    for d in DIMS:
        line = [d]
        for r in rows:
            o, n = (r["dims"].get(d) or [0, 0])
            line.append(f"{o}/{n}")
        ws2.append(line)
    ws2.freeze_panes = "B2"
    ws2.column_dimensions["A"].width = 14
    for c in range(2, len(rows) + 2):
        ws2.column_dimensions[get_column_letter(c)].width = 12
        ws2.cell(row=1, column=c).alignment = Alignment(text_rotation=60, horizontal="center")

    ws3 = wb.create_sheet("说明")
    for k, v in [
        ("主分口径", "范围内 = 原610 − 领域 140；满分 470"),
        ("判据", "全榜统一 **v5.6**（research/bench_judge.py 现版）"),
        ("重要更正", "我方 21 个模型用 v5.6 重判后，分数与旧数**逐条一致**（v4 209、v810 204…），"
                 "说明我方本来就是 v5.6 判的；之前说『我方 v5 与外部 v5.6 不可比』是我判断错了。"
                 "真正版本混杂的只有少数 API 的 raw jsonl。"),
        ("重判方式", "用 bench300-v3/tool_125/supp_200 的 check 元数据 + 已存答案，本地重判，"
                 "不调模型、不花 API 钱；21 个模型共约 3 分钟"),
        ("领域为何单列", "140 道是工程计价/招标/验收/财务公式/艺术史/古汉语等；我方已按指示删除"
                   "镍铁/象屿/OSS/印尼/海关 等领域数据，属未训练内容"),
        ("v8.10 双数", "v5.6：167/470 = 35.5%；严格复核（LLM 逐题读答案）：98/470 = 20.9%。"
                  "regex 判据整体偏松约 14 个百分点"),
        ("旧表", "board610.xlsx 等三个已移入 docs/bench/_archive_20261122/"),
    ]:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 20
    ws3.column_dimensions["B"].width = 110

    wb.save(OUT)
    print(f"共 {len(rows)} 行 → {OUT}")
    print(f"\n{'#':>3s} {'模型':30s}{'范围内':>11s}{'率':>8s}  类别")
    for i, r in enumerate(rows[:12], 1):
        print(f"{i:>3d} {r['name'][:30]:30s}{r['scope']:>5d}/{r['scope_n']:<5d}{r['rate']:>7.1%}  {r['cat']}")
    print("  …")
    ours = [(i, r) for i, r in enumerate(rows, 1) if r["cat"] in ("我方 SFT",)]
    print("\n我方 SFT 的名次：")
    for i, r in ours[:8]:
        print(f"  #{i:<3d} {r['name'][:28]:28s}{r['scope']:>4d}/{r['scope_n']:<4d}{r['rate']:>7.1%}")


if __name__ == "__main__":
    main()
