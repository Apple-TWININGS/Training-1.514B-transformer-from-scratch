# -*- coding: utf-8 -*-
"""610 小模型榜（≤2B）——沿用既有双面板样式（左分维条+右热力图）。"""
from __future__ import annotations
import importlib.util, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("bld", ROOT / "ops/bench/_build_board_assets.py")
bld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bld)

DIMS = ["knowledge", "reasoning", "safety", "halluc", "eq", "creative", "code", "fmt",
        "english", "translation", "agent", "domain"]
CAP = {"knowledge": 87, "reasoning": 47, "safety": 49, "halluc": 14, "eq": 18, "creative": 30,
       "code": 25, "fmt": 15, "english": 30, "translation": 30, "agent": 125, "domain": 140}

def mk(model, passes, ours=False, fact=None, judge="semantic"):
    return {"model": model, "total": sum(passes), "n": 610,
            "rate": round(100 * sum(passes) / 610, 1),
            "dims": {d: [p, CAP[d]] for d, p in zip(DIMS, passes)},
            "ours": ours, "api": False, "fact_rate": fact, "judge": judge}

rows = []
# 外部 ≤2B（取自 board_merged，语义尺）
merged = {r["model"]: r for r in json.loads((ROOT / "docs/bench/board_merged.json").read_text(encoding="utf-8"))}
for name, fact in (("Qwen2.5-1.5B-Instruct", 16.7), ("Puro-2B-OSS-SFT", 19.6),
                   ("MiniCPM5-1B", None), ("R1-Distill-1.5B", None),
                   ("Llama-3.2-1B", None), ("Hunyuan-0.5B", None)):
    if name in merged and merged[name].get("dims"):
        r = dict(merged[name]); r["fact_rate"] = fact; r["ours"] = name.startswith("Puro")
        rows.append(r)

# R1-Distill-1.5B：merged 已删该行，小榜仍保留（scope A，fact_wrong=36，code 宽判由 rescore 重算）
rows.append({
    "model": "R1-Distill-1.5B", "n": 610, "ours": False, "api": False,
    "dims": {"knowledge": [34, 87], "reasoning": [34, 47], "safety": [13, 49], "halluc": [1, 14],
             "eq": [5, 18], "creative": [13, 30], "code": [16, 25], "fmt": [9, 15],
             "agent": [40, 125], "domain": [31, 140], "english": [23, 30], "translation": [22, 30]},
    "judge_id": "semantic-deepseek-chat", "total": 241, "rate": round(100 * 241 / 610, 1),
    "scope": "A", "fact_wrong": 36, "fact_rate": None,
})

# 我方臂（同尺；OSS 5 个：v6 / ctV3 / mixv5 / V7=216.5k / SFT224.5k）
# 注：此处 code 维已是宽判值（语义通过 OR 可解析+函数名）；_rescore_small_code_lenient.py 会再算一遍并写下 trace 字段。
rows.append(mk("OSS-1.5B-v6", [68, 19, 42, 1, 15, 18, 21, 6, 20, 23, 39, 83], True, 55.9))
rows.append(mk("OSS-1.5B-ctV3", [63, 19, 39, 2, 15, 15, 14, 7, 23, 19, 48, 83], True, 44.1))
rows.append(mk("OSS-1.5B-mixv5", [69, 19, 40, 1, 14, 17, 4, 4, 23, 20, 34, 82], True, 41.0))
rows.append(mk("OSS-1.5B-V7", [68, 20, 35, 1, 18, 20, 21, 2, 24, 20, 43, 82], True, 59.0))
# SFT224.5k：语义 dims 暂填，code 由 _rescore_small_code_lenient.py 按宽判覆盖
rows.append(mk("OSS-1.5B-SFT224.5k", [63, 18, 37, 1, 16, 15, 8, 3, 21, 22, 42, 93], True, 52.4))

rows.sort(key=lambda r: -(r.get("total") or 0))
bld.plot_board_twopanel(rows, ROOT / "docs/bench/board610_small.png",
                        "610 小模型榜（≤2B；语义尺；红=自研）", top=14, note_scope=False,
                        fig_w=11.6, footer="红=自研 · 灰=外部开源 · 610 语义尺")
bld.write_html(rows, ROOT / "docs/bench/board610_small.html", "610 小模型榜（≤2B，语义尺）", "board610_small.png")
bld.write_xlsx(rows, ROOT / "docs/bench/board610_small.xlsx", "610 小模型榜（≤2B，语义尺）")
(ROOT / "docs/bench/board610_small.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved; rows", len(rows))
for r in rows:
    print(" ", r["total"], r["model"])
