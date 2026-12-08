# -*- coding: utf-8 -*-
"""构建「语义口径」610 榜（DeepSeek semantic rejudge，统一一把尺子）。

来源：
  .cache/sem_*.json        各臂语义重判（610.semantic / by_dim_semantic）
  docs/bench/_rejudge_api.json   API 锚点语义重判
  docs/bench/board_merged.json   历史语义行（Qwen4-MAX / 32B+LoRA / 7B LoRA 等）

产出：docs/bench/board610_semantic.{json,png,html,xlsx}
"""
from __future__ import annotations
import glob
import importlib.util
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs/bench"
DIM_KEYS = ["knowledge","reasoning","safety","halluc","eq","creative","code","fmt","english","translation","agent","domain"]
DIM_MAX = {"knowledge":87,"reasoning":47,"safety":49,"halluc":14,"eq":18,"creative":30,"code":25,"fmt":15,
           "english":30,"translation":30,"agent":125,"domain":140}


def main() -> int:
    spec = importlib.util.spec_from_file_location("bba", ROOT / "ops/bench/_build_board_assets.py")
    bba = importlib.util.module_from_spec(spec); spec.loader.exec_module(bba)
    rows = {}

    def add(name, total, dims=None, src="sem"):
        if total is None: return
        rows[name] = {"model": name, "total": int(total), "n": 610,
                      "rate": round(100 * int(total) / 610, 1),
                      "judge_id": "semantic-deepseek-chat", "judge": "DeepSeek semantic（语义口径）",
                      "dims": {k: [int(v), DIM_MAX[k]] for k, v in (dims or {}).items() if k in DIM_MAX},
                      "ours": src == "ours", "api": src == "api"}

    # 1) 各臂 sem_*.json（跳过与已有别名重复的外部重判）
    ALIAS = {"fair_qwen3_32b_chat": "Qwen3-32B (460/566)",
             "fair_qwen7b_lora_chat": "Qwen2.5-7B-LoRA（语义549）",
             "fair_qwen7b_base_chat": "Qwen2.5-7B-Instruct（语义541）",
             "ext_qwen25_1p5b": "Qwen2.5-1.5B-Instruct", "ext_qwen3_1p7b": "Qwen3-1.7B"}
    for p in sorted(glob.glob(str(ROOT / ".cache/sem_*.json"))):
        try: d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
        except Exception: continue
        c610 = d.get("610") or {}
        if not c610.get("semantic"): continue
        name = re.sub(r"^sem_", "", pathlib.Path(p).stem)
        name = ALIAS.get(name, name)
        add(name, c610["semantic"], c610.get("by_dim_semantic"), src="ours")

    # 2) API 锚点
    api = json.loads((BENCH / "_rejudge_api.json").read_text(encoding="utf-8"))
    for name, v in api.items():
        if isinstance(v, dict) and v.get("total"):
            dims = {k: (v.get("dims") or {}).get(k, [0, 0])[0] for k in DIM_KEYS}
            add(name, v["total"], dims, src="api")

    # 3) merged 里的语义行（历史记录）
    merged = json.loads((BENCH / "board_merged.json").read_text(encoding="utf-8"))
    for r in merged["rows"]:
        if r.get("judge_id") == "semantic-deepseek-chat" and r.get("total"):
            dims = {k: (r.get("dims") or {}).get(k, [0,0])[0] for k in DIM_KEYS}
            add(str(r["model"]), r["total"], dims, src="api")

    out = sorted(rows.values(), key=lambda r: -r["total"])
    (BENCH / "board610_semantic.json").write_text(json.dumps({"title": "610 语义榜（DeepSeek semantic）", "rows": out},
                                                             ensure_ascii=False, indent=1), encoding="utf-8")
    bba.plot_board_twopanel(out, BENCH / "board610_semantic.png",
                            "610 board — semantic ruler (DeepSeek rejudge; same ruler for every row)", top=40, max_ours=12)
    bba.write_html(out, BENCH / "board610_semantic.html", "610 语义榜（DeepSeek semantic 重判）", "board610_semantic.png")
    bba.write_xlsx(out, BENCH / "board610_semantic.xlsx", "610 语义榜")
    print("rows", len(out))
    for r in out[:15]:
        print(r["total"], r["model"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
