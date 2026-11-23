# -*- coding: utf-8 -*-
"""把 `docs/bench/strict1123.json`（统一 Flash 严判）写进 `docs/bench/board610.json` 的每一行。

新增字段：`strict`（Σv，满分 610）、`strict_rate`（百分比，1 位小数）。
没被判过的行**不写**（保持 None），渲染层显示「—」，绝不拿 regex 冒充严判。
"""
from __future__ import annotations

import json
import pathlib
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = pathlib.Path(__file__).resolve().parents[2]
BOARD = ROOT / "docs/bench/board610.json"
#: 优先用 0/1 口径（`strict_bin1123.json`，来自已有的逐题判定记录）；
#: 老文件 `strict1123.json` 是「含 0.5」的连续分，仅作档案，不上榜。
STRICT = ROOT / "docs/bench/strict_bin1123.json"
if not STRICT.is_file():
    STRICT = ROOT / "docs/bench/strict1123.json"


def main() -> int:
    board = json.loads(BOARD.read_text(encoding="utf-8"))
    st = json.loads(STRICT.read_text(encoding="utf-8"))
    scores = st["scores"]
    hit, miss = 0, []
    for r in board["rows"]:
        s = scores.get(r["model"])
        if s is None:
            r.pop("strict", None)
            r.pop("strict_rate", None)
            miss.append(r["model"])
            continue
        #: 两个 schema：0/1 口径用 `ok`，连续分口径用 `score`
        raw = s.get("score", s.get("ok"))
        r["strict"] = round(float(raw), 1)
        r["strict_rate"] = float(s["rate"])
        hit += 1
    board["_strict"] = {
        "judge": st["meta"].get("judge") or st["meta"].get("protocol", ""),
        "rubric": st["meta"].get("rubric") or st["meta"].get("sources", ""),
        "keys": st["meta"].get("keys") or st["meta"].get("title", ""),
        "source": STRICT.name,
        "note": st["meta"].get("note") or st["meta"].get("why", ""),
    }
    BOARD.write_text(json.dumps(board, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✅ 写入 {hit} 行严判分；未判 {len(miss)} 行")
    if miss:
        print("   未判：", "、".join(miss))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
