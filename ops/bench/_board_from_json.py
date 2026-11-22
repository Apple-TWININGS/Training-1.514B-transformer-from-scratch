# -*- coding: utf-8 -*-
"""从 docs/bench/board610.json（唯一带全维度明细的底稿）重算「不含领域」榜。

为什么是它：里面 38 行每行都带 dims（含 domain [ok, 140]），
所以每个模型都能精确扣掉领域 140 题，不用再依赖散落的逐题 jsonl。

口径：范围内 = total − domain_ok，满分 470。
"""
from __future__ import annotations

import json
import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

SRC = pathlib.Path(r"docs\bench\board610.json")
d = json.loads(SRC.read_text(encoding="utf-8"))
print("title:", d.get("title"), "· 行数", len(d["rows"]))

rows = []
for r in d["rows"]:
    dims = r.get("dims") or {}
    dom = dims.get("domain") or [0, 0]
    scope = r["total"] - dom[0]
    sn = r["n"] - dom[1]
    rows.append({
        "model": r["model"], "params": r.get("params"), "total": r["total"], "n": r["n"],
        "dom_ok": dom[0], "dom_n": dom[1], "scope": scope, "scope_n": sn,
        "rate": scope / sn if sn else 0, "judge": r.get("judge"), "dims": dims,
    })
rows.sort(key=lambda x: -x["rate"])

print(f"\n{'模型':36s}{'原610':>7s}{'领域':>11s}{'范围内':>12s}{'得分率':>8s}")
for x in rows:
    print(f"{x['model'][:36]:36s}{x['total']:>7d}{x['dom_ok']:>6d}/{x['dom_n']:<4d}"
          f"{x['scope']:>6d}/{x['scope_n']:<5d}{x['rate']:>7.1%}")

out = pathlib.Path(r"dist\20261122\review\board_nodomain.json")
out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n→ {out}")
