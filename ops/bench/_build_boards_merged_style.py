# -*- coding: utf-8 -*-
"""按 board_merged 的双面板风格（总分条 + 12 维热力图）重建三张 610 榜：

  1) 规则榜   board610.{png,html} + board610-v2.xlsx
  2) 语义榜   board610_semantic.{png,html,xlsx}
  3) 当前视图 board610_current.{png,html,xlsx}   (剔除 500M 历史臂 + 外部底座 LoRA)
"""
from __future__ import annotations
import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT / "docs/bench"
spec = importlib.util.spec_from_file_location("bba", ROOT / "ops/bench/_build_board_assets.py")
bba = importlib.util.module_from_spec(spec); spec.loader.exec_module(bba)

M500 = {"ms", "ms5", "ms6", "ms7", "gen", "pro", "B500pro"}


def main() -> int:
    rule = json.loads((BENCH / "board610.json").read_text(encoding="utf-8"))["rows"]
    sem = json.loads((BENCH / "board610_semantic.json").read_text(encoding="utf-8"))["rows"]

    rule = [r for r in rule if r.get("model") != "V10"]
    cur = [r for r in rule if str(r.get("model")) not in M500 and r.get("base_type") != "外部底座-LoRA"]

    # 1) 规则榜
    bba.plot_board_twopanel(rule, BENCH / "board610.png",
                            "610 board — rule ruler (v5.6+patch, 0/1)", top=26, max_ours=10)
    bba.write_html(rule, BENCH / "board610.html", "610 规则榜（v5.6+patch）", "board610.png")
    bba.write_xlsx(rule, BENCH / "board610-v2.xlsx", "610 规则榜")

    # 2) 语义榜
    bba.plot_board_twopanel(sem, BENCH / "board610_semantic.png",
                            "610 board — semantic ruler (DeepSeek rejudge; legacy rows marked)", top=30, max_ours=10)
    bba.write_html(sem, BENCH / "board610_semantic.html", "610 语义榜（DeepSeek semantic）", "board610_semantic.png")
    bba.write_xlsx(sem, BENCH / "board610_semantic.xlsx", "610 语义榜")

    # 3) 当前视图
    bba.plot_board_twopanel(cur, BENCH / "board610_current.png",
                            "610 board — current view (self-trained 1.5B arms + anchors; 500M excluded)", top=30, max_ours=16)
    bba.write_html(cur, BENCH / "board610_current.html", "610 当前视图", "board610_current.png")
    bba.write_xlsx(cur, BENCH / "board610_current.xlsx", "610 当前视图")
    print("rule", len(rule), "| semantic", len(sem), "| current", len(cur))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
