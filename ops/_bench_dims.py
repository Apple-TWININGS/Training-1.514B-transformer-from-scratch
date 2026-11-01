# -*- coding: utf-8 -*-
"""看 `_bench200b.json` 里各维度到底考什么（每维挑几道原题，不加工）。"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
items = json.loads((G / "_bench200b.json").read_text(encoding="utf-8"))
print(f"共 {len(items)} 道 · 维度分布：{dict(Counter(i.get('dim') for i in items))}")
for dim in ("instr", "fmt", "know2", "creative"):
    sub = [i for i in items if i.get("dim") == dim]
    print()
    print("=" * 100)
    print(f"【{dim}】{len(sub)} 道")
    print("=" * 100)
    for it in sub[:4]:
        q = str(it.get("q", "")).replace("\n", " ⏎ ")
        want = str(it.get("want", ""))[:70]
        chk = it.get("check")
        chk_s = chk if isinstance(chk, str) else json.dumps(chk, ensure_ascii=False)
        print(f"  问：{q[:110]}")
        print(f"     要：{want}")
        print(f"     判：{chk_s[:110]}")
