# -*- coding: utf-8 -*-
"""610 小模型榜（≤2B，语义尺，无 API 锚点）——2026-12-13 版。

数据源：docs/bench/board_merged.json（语义/scope A 与事实错误率），只保留 ≤2B 的开源/自研臂。
输出：docs/bench/board610_small.{png,html,xlsx,json}
"""
from __future__ import annotations
import importlib.util, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bld", ROOT / "ops/bench/_build_board_assets.py")
bld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bld)

SMALL = {
    "Qwen2.5-1.5B-Instruct": "1.5B",
    "Puro-2B-OSS-SFT": "2B",
    "MiniCPM5-1B": "1B",
    "OSS-1.5B-v6 (12-13)": "1.5B",
    "OSS-1.5B-ctV3": "1.5B",
    "R1-Distill-1.5B": "1.5B",
    "Llama-3.2-1B": "1.2B",
    "Hunyuan-0.5B": "0.5B",
}

merged = json.loads((ROOT / "docs/bench/board_merged.json").read_text(encoding="utf-8"))
rows = []
for r in merged:
    if r["model"] in SMALL:
        x = dict(r)
        x["params"] = SMALL[r["model"]]
        x["api"] = False
        rows.append(x)
rows.sort(key=lambda r: -(r.get("total") or 0))
print("rows", len(rows))
for r in rows:
    print(f'  {r["total"]:>3} fact={r.get("fact_rate","—")} {r["model"]}')

out_json = ROOT / "docs/bench/board610_small.json"
out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
bld.plot_board(rows, ROOT / "docs/bench/board610_small.png",
               "610 小模型榜（≤2B；语义尺，红=自研）", top=20)
bld.write_html(rows, ROOT / "docs/bench/board610_small.html", "610 小模型榜（≤2B，语义尺）", "board610_small.png")
bld.write_xlsx(rows, ROOT / "docs/bench/board610_small.xlsx", "610 小模型榜（≤2B，语义尺）")
print("saved small board assets")
