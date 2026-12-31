# -*- coding: utf-8 -*-
"""旧尺小模型大全（47 臂，v5.6+patch 判据）——历史存档，不和新尺直接比。"""
from __future__ import annotations
import importlib.util, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bld", ROOT / "ops/bench/_build_board_assets.py")
bld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bld)

rows = json.loads((ROOT / "docs/bench/board610_small.plot.json").read_text(encoding="utf-8"))["rows"]
bld.plot_board_twopanel(rows, ROOT / "docs/bench/board610_small_legacy.png",
                        "610 小模型榜（历史存档；v5.6+patch 旧判据，勿与新尺混比）", top=47)
print("saved legacy board", len(rows), "rows")
