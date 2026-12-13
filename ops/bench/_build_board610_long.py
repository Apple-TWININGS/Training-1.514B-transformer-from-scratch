# -*- coding: utf-8 -*-
"""生成 610-long v1 小榜图（docs/bench/board610_long.png）。"""
from __future__ import annotations
import importlib.util, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bld", ROOT / "ops/bench/_build_board_assets.py")
bld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bld)

res = {}
for name in ("v6", "mixv5", "ctv3", "t2rbump"):
    p = ROOT / f".cache/longsem_{name}.json"
    if p.exists():
        res[name] = json.loads(p.read_text(encoding="utf-8"))

label = {"v6": "OSS-1.5B-v6（长答重训）", "mixv5": "OSS-1.5B-mixv5",
         "ctv3": "OSS-1.5B-ctV3（旧最高分）", "t2rbump": "OSS-1.5B-t2r-bump（旧长答臂）"}
rows = []
for k, d in res.items():
    dims = {}
    for dim, v in d.get("dims", {}).items():
        dims[dim] = [v["ok"], v["n"]]
    rows.append({"model": label[k], "total": d.get("sem_total", d["rule_total"]),
                 "dims": dims, "ours": True, "api": False,
                 "rate": round(100 * d.get("sem_total", d["rule_total"]) / 610, 1)})
rows.sort(key=lambda r: -r["total"])
out = ROOT / "docs/bench/board610_long.png"
bld.plot_board(rows, out, "610-long v1（结构化长答尺；规则 + 语义捞回）", top=10)
print("saved", out)
