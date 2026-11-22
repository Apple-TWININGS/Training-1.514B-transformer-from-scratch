# -*- coding: utf-8 -*-
"""对比两套判据：board610.json(v5.6) vs dist/api_runs/*_610_raw.jsonl(v5)。"""
from __future__ import annotations

import json
import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

board = json.loads(pathlib.Path(r"docs\bench\board610.json").read_text(encoding="utf-8"))
bmap = {}
for r in board["rows"]:
    dims = r.get("dims") or {}
    dom = dims.get("domain") or [0, 0]
    bmap[r["model"]] = {"total": r["total"], "dom_ok": dom[0], "scope": r["total"] - dom[0],
                        "judge": r.get("judge")}

raw = {}
for p in sorted(pathlib.Path(r"dist\api_runs").glob("*_610_raw.jsonl")):
    stem = p.name.replace("_610_raw.jsonl", "")
    ok = dom = 0
    import collections
    dim = collections.Counter()
    okd = collections.Counter()
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        d = str(r.get("dim") or "?")
        v = bool(r.get("ok"))
        dim[d] += 1
        okd[d] += v
        ok += v
    raw[stem] = {"total": ok, "dom_ok": okd["domain"], "scope": ok - okd["domain"]}

print(f"{'模型':24s}{'v5 raw':>10s}{'v5.6 board':>12s}{'差':>7s}{'v5范围':>9s}{'v5.6范围':>10s}{'差':>6s}")
pairs = []
for k in sorted(raw):
    match = [m for m in bmap if k.replace("-", "") in m.replace("-", "").replace("（", "").replace("）", "")]
    if not match:
        pairs.append((k, raw[k]["total"], None, raw[k]["scope"], None))
        continue
    m = match[0]
    pairs.append((k, raw[k]["total"], bmap[m]["total"], raw[k]["scope"], bmap[m]["scope"]))
for k, t5, t56, s5, s56 in pairs:
    if t56 is None:
        print(f"{k[:24]:24s}{t5:>10d}{'—':>12s}{'—':>7s}{s5:>9d}{'—':>10s}{'—':>6s}")
    else:
        print(f"{k[:24]:24s}{t5:>10d}{t56:>12d}{t56-t5:>+7d}{s5:>9d}{s56:>10d}{s56-s5:>+6d}")
