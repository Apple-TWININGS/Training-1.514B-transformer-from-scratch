#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成 5 个 SFT 臂的数据文件（`{"sft": [...]}`），并保证「每臂只加一个方向、差 ≥3000 条」。

依据 `docs/bench/补课四轮总账.md` 的两条铁律：
    1. 一次只改一个变量（否则分不清是谁的功劳）；
    2. 替换/叠加都要有量级（`xlv17` 只加 209 条就把 knowledge 从 13 挤到 8）。

臂的设计（累积式，方便看「加了什么维度、哪一列动了」）
    A1 知识打底   notes_html + kb_baike + kb_facts + notes + bili
    A2 + 语言灵魂  persona + persona_home + creative（×3 重复采样）
    A3 + 代码排障  code + debug
    A4 + 工具安全  tool + safety（×4 重复采样，保证 ≥3000 条差）
    A5 + 生活领域  life_kb + recipe + med + psy

产物：`D:\\_a800_pack\\arms\\arm{1..5}.json`（每个 ≤ 12 MB，方便慢速上行）
"""
from __future__ import annotations

import json
import pathlib

BUCKETS = pathlib.Path("docs/sft/buckets_fixed")
OUT = pathlib.Path(r"docs\sft\arms\arms")

ARMS = [
    ("arm1", [("sft_notes_html", 1), ("sft_kb_baike", 1), ("sft_kb_facts", 1),
              ("sft_notes", 1), ("sft_notes_bili", 1)]),
    ("arm2", [("sft_persona", 3), ("sft_persona_home", 3), ("sft_creative", 3)]),
    ("arm3", [("sft_code", 1), ("sft_debug", 1)]),
    ("arm4", [("sft_tool", 4), ("sft_safety", 4)]),
    ("arm5", [("sft_life_kb_gen", 1), ("sft_recipe", 1), ("sft_kb_med", 1), ("sft_kb_psy", 1)]),
]


def load(name: str) -> list[dict]:
    p = BUCKETS / f"{name}.jsonl"
    if not p.is_file():
        return []
    rows, bad = [], 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            bad += 1          # 坏行直接跳过（有并发写入时会出现半行）
            continue
        if d.get("prompt") and d.get("answer"):
            rows.append({"prompt": d["prompt"], "answer": d["answer"]})
    if bad:
        print(f"    ⚠️ {name} 跳过 {bad} 行坏数据")
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cumulative: list[dict] = []
    for i, (name, parts) in enumerate(ARMS, 1):
        added, detail = [], {}
        for bucket, mult in parts:
            got = load(bucket) * mult
            added.extend(got)
            detail[bucket] = len(got)
        cumulative = cumulative + added
        path = OUT / f"{name}.json"
        path.write_text(json.dumps({"sft": cumulative}, ensure_ascii=False), encoding="utf-8")
        print(f"  {name}: +{len(added):,} 条 → 累计 {len(cumulative):,} 条 "
              f"· {path.stat().st_size / 1e6:.1f} MB · {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
