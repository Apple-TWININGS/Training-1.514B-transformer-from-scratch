# -*- coding: utf-8 -*-
"""从 board610.json 打印 README 用的 markdown 榜（含严判列），按 610 降序。"""
from __future__ import annotations

import json
import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
d = json.loads((ROOT / "docs/bench/board610.json").read_text(encoding="utf-8"))
rows = sorted(d["rows"], key=lambda r: -(r.get("total") or 0))
print("| # | Model | 610 | 严判/610 | 严判% | Domain/140 |")
print("|---|---|---|---|---|---|")
for i, r in enumerate(rows, 1):
    name = r["model"]
    if r.get("ours"):
        name = f"**{name}**"
    st = r.get("strict")
    str_rate = r.get("strict_rate")
    st_s = f"{st:.0f}" if st is not None else "—"
    st_p = f"{str_rate:.1f}%" if str_rate is not None else "—"
    dom = (r.get("dims") or {}).get("domain") or ["—", "—"]
    print(f"| {i} | {name} | {r['total']} | {st_s} | {st_p} | {dom[0]} |")
