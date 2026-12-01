# -*- coding: utf-8 -*-
"""按「统一语义总分」（board_merged.json）重画 610 总榜 / 小模型榜。

口径（2026-12-01 用户确认）：
  · 外部模型全保留，用更新后的成绩（R1-7B 425 / R1-1.5B 308 / Hunyuan-0.5B 287 …）；
  · 我方只留最强的两个 SFT 臂，参赛展示名：
      safety-boost -> OSS-1.5B-safety (305)
      legal-boost  -> OSS-1.5B-Legal  (304)
  · 产出两张：总榜（含 API 锚点 board610_semantic_total.png）与小模型榜（无 API 锚点
    board610_small_semantic.png）；热力图分维用 board_merged 的语义分维。

用法：python ops/bench/_make_semantic_board.py
"""
from __future__ import annotations

import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ops" / "bench"))
import _build_board_assets as B  # noqa: E402

BENCH = REPO / "docs" / "bench"
KEEP_OURS = {"safety-boost-b100-lr1e-6", "legal-boost-b100-lr1e-6"}
#: 参赛展示名（内部 model ID 不变，只在图上显示）
B.ALIAS["safety-boost-b100-lr1e-6"] = "OSS-1.5B-safety"
B.ALIAS["legal-boost-b100-lr1e-6"] = "OSS-1.5B-Legal"


def main() -> int:
    rows = B.load_rows(BENCH / "board_merged.json")
    keep = [r for r in rows if (not r.get("ours")) or r["model"] in KEEP_OURS]
    small = [r for r in keep if not r.get("api")]
    print(f"merged {len(rows)} -> total {len(keep)} · small {len(small)}")
    B.plot_board_twopanel(
        keep, BENCH / "board610_semantic_total.png",
        "610 total board — unified semantic total (external models + OSS-1.5B-safety 305 / OSS-1.5B-Legal 304)",
        top=len(keep), max_ours=None)
    B.plot_board_twopanel(
        small, BENCH / "board610_small_semantic.png",
        "610 small-model board — unified semantic total (no API anchors; external models + OSS-1.5B-safety / OSS-1.5B-Legal)",
        top=len(small), max_ours=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
