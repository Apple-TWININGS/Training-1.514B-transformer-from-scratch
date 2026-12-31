#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Update board_merged (610-v1 semantic/scope-A board) with the two strongest
1.5B arms (2026-12-30): SFT-10.2 final and SFT-Soup (V38 soup_v28_replace).

Their 610-v1 answers were generated with the current local models and scored by
the historical judge_v5 + DeepSeek semantic + fact gate:
  SFT-10.2: rule 334, semantic 367, scope A 337 (core fact wrong 30/151)
  SFT-Soup: rule 350, semantic 380, scope A 355 (core fact wrong 25/154)
The rows are marked scope=sem (consistent with the existing OSS-1.5B-v5/v6 rows
in the merged board); the scope-A values are carried as metadata and in the
footnote of the paper table.  DeepSeek-Flash stays 589 (user request).
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs/bench"
CACHE = ROOT / ".cache"
DIM_ORDER = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code", "fmt", "english", "translation", "agent", "domain"]
DIM_MAX = {"knowledge": 87, "reasoning": 47, "safety": 49, "halluc": 14, "eq": 18, "creative": 30,
           "code": 25, "fmt": 15, "english": 30, "translation": 30, "agent": 125, "domain": 140}


def load_sem(name: str):
    d = json.loads((CACHE / name).read_text(encoding="utf-8"))
    c = d.get("610") or {}
    dims = {}
    for k, v in (c.get("by_dim_semantic") or {}).items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            dims[k] = [int(v[0]), int(v[1])]
        elif k in DIM_MAX:
            dims[k] = [int(v), DIM_MAX[k]]
    return int(c.get("semantic") or 0), dims


def main() -> int:
    path = BENCH / "board_merged.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    # backup once
    bak = CACHE / "board_merged.before-20261230.json"
    if not bak.exists():
        bak.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    drop_names = {"OSS-1.5B-SFT-10.2 final", "OSS-1.5B-SFT-Soup", "SFT-10.2 final", "SFT-Soup"}
    rows = [r for r in rows if r.get("model") not in drop_names]

    specs = [
        ("OSS-1.5B-SFT-10.2 final", "sem_sft102_v1.json", 30, 151, 337,
         "2026-12-30; 610-v1 semantic (scope A 337, core fact wrong 30/151)"),
        ("OSS-1.5B-SFT-Soup", "sem_soup_v1.json", 25, 154, 355,
         "2026-12-30; V38 soup_v28_replace; 610-v1 semantic (scope A 355, core fact wrong 25/154)"),
    ]
    for name, semfile, fw, checked, score_a, src in specs:
        total, dims = load_sem(semfile)
        if not dims:
            raise SystemExit(f"no dims in {semfile}")
        rows.append({
            "model": name, "total": total, "dims": dims, "src": src,
            "n": 610, "rate": round(100 * total / 610, 1),
            "ours": True, "api": False, "scope": "sem",
            "fact_wrong": fw, "fact_rate": round(100 * fw / checked, 1),
            "fact_checked": checked, "scope_A": score_a,
            "semantic": total,
        })
    rows.sort(key=lambda r: -(r.get("total") or 0))
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    # rebuild the PNG
    spec = importlib.util.spec_from_file_location("bs", ROOT / "ops/bench/_build_semantic_board.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    bs.plot_semantic(rows, BENCH / "board_merged.png",
                     "610 board — 610-v1, scope A where fact-checked; sem-only rows marked")
    print("rows", len(rows))
    for r in rows[:8]:
        print(f"{r['total']:>4} {r['model']}")
    print("wrote", path, "and", BENCH / "board_merged.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
