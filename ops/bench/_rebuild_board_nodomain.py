# -*- coding: utf-8 -*-
"""把 610 榜改成「不含领域」的双口径，并重写 Excel（2026-11-22）。

为什么改（用户判断，数据支持）：
  610 里 140 道是领域细节题（工程计价/招标/验收/财务公式/艺术史/古汉语…）。
  我们这条线按指示把 镍铁/象屿/OSS/印尼/海关 等领域数据全删了，这些题属于**没教过**；
  外部模型和别的臂也统一扣掉，才谈得上横向比。

产物：docs/bench/board610-v2.xlsx（旧文件不动）
      · 总榜：范围内分（470 制）+ 领域 140（仅参考）+ 原 610
      · 维度：按维度拆（不含领域）
      · 说明：口径、判据版本、缺口
"""
from __future__ import annotations

import collections
import glob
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

DOMAIN = "domain"
SUITES = ("v3", "tool", "supp")
OUT = pathlib.Path(r"docs\bench\board610-v2.xlsx")


def load_jsonl(p: pathlib.Path) -> list[dict]:
    try:
        return [json.loads(l) for l in p.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    except Exception:
        return []


def score_one(prefix: pathlib.Path) -> dict | None:
    """给一个模型（prefix + _610_v3.jsonl 这种）算双口径。"""
    dim = collections.Counter()
    okd = collections.Counter()
    total = ok = 0
    found = False
    suite_ok = {}
    for s in SUITES:
        p = pathlib.Path(f"{prefix}_610_{s}.jsonl")
        if not p.is_file():
            continue
        found = True
        rows = load_jsonl(p)
        so = st = 0
        for r in rows:
            d = str(r.get("dim") or "?")
            okv = bool(r.get("ok"))
            dim[d] += 1
            okd[d] += okv
            total += 1
            ok += okv
            so += okv
            st += 1
        suite_ok[s] = (so, st)
    if not found:
        return None
    dom_n = dim[DOMAIN]
    dom_ok = okd[DOMAIN]
    return {"total": total, "ok": ok, "dom_n": dom_n, "dom_ok": dom_ok,
            "scope_n": total - dom_n, "scope_ok": ok - dom_ok,
            "by_dim": {d: (okd[d], dim[d]) for d in dim}, "suites": suite_ok}


def collect() -> dict[str, dict]:
    res: dict[str, dict] = {}
    # 外部模型 + 我们历史上的版本（都在 dist/api_runs/eval_hf 和 dist/20261122）
    for d, tag in ((pathlib.Path(r"dist\api_runs\eval_hf"), ""), (pathlib.Path(r"dist\20261122"), "")):
        for p in sorted(d.glob("*_610_v3.jsonl")):
            name = p.name.replace("_610_v3.jsonl", "")
            if name in res:
                continue
            s = score_one(d / name)
            if s:
                res[name] = s
    return res


def main() -> None:
    res = collect()
    if not res:
        print("没找到任何逐题数据")
        return

    rows = []
    for name, s in res.items():
        rate = s["scope_ok"] / s["scope_n"] if s["scope_n"] else 0
        rows.append((name, s["scope_ok"], s["scope_n"], rate, s["dom_ok"], s["dom_n"],
                     s["ok"], s["total"]))
    rows.sort(key=lambda r: -r[3])

    print(f"{'模型':28s} {'范围内':>12s} {'得分率':>7s} {'领域':>10s} {'原610':>10s}")
    for name, so, sn, rate, do, dn, o, t in rows:
        print(f"{name[:28]:28s} {so:>5d}/{sn:<6d} {rate:>6.1%} {do:>4d}/{dn:<5d} {o:>4d}/{t:<5d}")

    # ---- 写 Excel ----
    wb = Workbook()
    ws = wb.active
    ws.title = "总榜-不含领域"
    head = ["#", "模型", "范围内得分", "范围内满分", "得分率", "领域(仅参考)", "领域满分",
            "原610总分", "原610满分", "说明"]
    ws.append(head)
    for i, (name, so, sn, rate, do, dn, o, t) in enumerate(rows, 1):
        note = "领域题未训练" if name.startswith(("v", "arm", "ms", "s16")) else ""
        ws.append([i, name, so, sn, round(rate, 4), do, dn, o, t, note])
    ws.freeze_panes = "A2"
    for c in range(1, len(head) + 1):
        ws.cell(row=1, column=c).font = Font(bold=True)
        ws.column_dimensions[get_column_letter(c)].width = 16 if c > 2 else 8
    ws.column_dimensions["B"].width = 30

    # 维度表（不含领域）
    ws2 = wb.create_sheet("维度-不含领域")
    dims = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code",
            "fmt", "english", "translation", "agent"]
    ws2.append(["维度"] + [r[0] for r in rows])
    for d in dims:
        line = [d]
        for name, *_ in rows:
            okd, n = res[name]["by_dim"].get(d, (0, 0))
            line.append(f"{okd}/{n}")
        ws2.append(line)
    ws2.freeze_panes = "B2"
    ws2.column_dimensions["A"].width = 14
    for c in range(2, len(rows) + 2):
        ws2.column_dimensions[get_column_letter(c)].width = 14
        ws2.cell(row=1, column=c).alignment = Alignment(text_rotation=60, horizontal="center")

    ws3 = wb.create_sheet("说明")
    notes = [
        ("口径", "610 = v3 285 + 工具 125 + 知识补充 200；其中 140 道属『领域』维度"),
        ("本表主分", "范围内得分 = 总分 − 领域140，满分 470"),
        ("领域单列原因", "我们这条线按指示删掉了 镍铁/象屿/OSS/印尼/海关 等领域数据，"
                     "这 140 道属未训练内容，不能与通用题混算"),
        ("外部模型", "同样扣掉领域题，只比『范围内 470』"),
        ("判据", "各模型生成时用的判据版本不同（v5 / v5.6），跨判据版本比较需谨慎"),
        ("已知缺口", "v8.10 的逐题数据来自严格复核（LLM 判卷），其余来自 regex 判据，"
                 "两者严格度不同，本表内不可直接混排"),
    ]
    for k, v in notes:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 16
    ws3.column_dimensions["B"].width = 90

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
