# -*- coding: utf-8 -*-
"""刷新 README.md 里的榜单表（保持其它文字不动）。"""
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
README = ROOT / "README.md"
txt = README.read_text(encoding="utf-8")
d = json.loads((ROOT / "docs/bench/board610.json").read_text(encoding="utf-8"))
rows = sorted(d["rows"], key=lambda r: -(r.get("total") or 0))

new = ["| # | Model | 610 (regex v5.6) | 严判/610 | 严判 % | Domain/140 |\n",
       "|---|---|---|---|---|---|\n"]
for i, r in enumerate(rows, 1):
    name = f"**{r['model']}**" if r.get("ours") else r["model"]
    st, rate = r.get("strict"), r.get("strict_rate")
    dom = (r.get("dims") or {}).get("domain") or ["—", "—"]
    new.append(f"| {i} | {name} | {r['total']} | "
               f"{'%.0f' % st if st is not None else '—'} | "
               f"{'%.1f%%' % rate if rate is not None else '—'} | {dom[0]} |\n")

start = txt.index("| # | Model | 610 (regex v5.6)")
end = txt.index("**Reading the table.**")
txt = txt[:start] + "".join(new) + "\n" + txt[end:]
README.write_text(txt, encoding="utf-8")
print(f"README 表已刷新：{len(rows)} 行")
