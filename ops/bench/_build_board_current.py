# -*- coding: utf-8 -*-
"""生成「当前视图」610 榜：只保留 1.5B 12 月新臂 + 外部锚点，500M 与历史臂移出主视图。

用法：python ops/bench/_build_board_current.py
产出：docs/bench/board610_current.{png,html,xlsx}
"""
from __future__ import annotations
import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs/bench"
spec = importlib.util.spec_from_file_location("bba", ROOT / "ops/bench/_build_board_assets.py")
bba = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bba)

M500 = {"ms", "ms5", "ms6", "ms7", "gen", "pro", "B500pro"}
HISTORY_PREFIX = ("v4", "v5", "v6", "v7", "v8", "v9", "v10", "V9", "V10", "V11", "soft_v", "8k-sft", "candidate", "V11")


def gen_of(r: dict) -> str:
    m = str(r.get("model"))
    if not r.get("ours"):
        return "外部"
    if m in M500:
        return "500M-历史"
    if m in ("t2r", "t2rb", "teacher", "teacher2", "295", "B", "long-v3c", "long-v3c-refuse",
             "soup-chatfix-cs-6535", "honest-v2-b100", "repair-boost-b100", "toolcot-v2-b100") or m.startswith("qwen2.5"):
        return "1.5B-12月"
    if any(m.startswith(p) for p in HISTORY_PREFIX):
        return "1.5B-历史"
    return "1.5B-其他"


def main() -> int:
    data = json.loads((BENCH / "board610.json").read_text(encoding="utf-8"))
    for r in data["rows"]:
        r["gen"] = gen_of(r)
    (BENCH / "board610_gen.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [r for r in data["rows"] if r["gen"] in ("1.5B-12月", "外部")]
    bba.plot_board_twopanel(rows, BENCH / "board610_current.png",
                            "610 board — current view (Dec-2026 arms + API anchors; 500M/history excluded)",
                            top=30, max_ours=12)
    bba.write_html(rows, BENCH / "board610_current.html", "610 当前榜（仅 12 月臂 + 外部锚点）", "board610_current.png")
    bba.write_xlsx(rows, BENCH / "board610_current.xlsx", "610 当前榜（仅 12 月臂 + 外部锚点）")
    print("current rows", len(rows), "| 500M rows", sum(1 for r in data["rows"] if r["gen"] == "500M-历史"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
