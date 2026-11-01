#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在 051 上直接从本地桶目录生成 5 个臂数据（不用再从笔记本上传 132 MB）。

与 `ops/train/_build_arms_500m.py` 的臂定义完全一致，只是把输入换成
`/root/autodl-tmp/data/buckets_dedup`，输出 `/root/autodl-tmp/data/arms/armN.json`。
"""
from __future__ import annotations

import json
import pathlib

BUCKETS = pathlib.Path("/root/autodl-tmp/data/buckets_dedup")
OUT = pathlib.Path("/root/autodl-tmp/data/arms")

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
            bad += 1
            continue
        if d.get("prompt") and d.get("answer"):
            rows.append({"prompt": d["prompt"], "answer": d["answer"]})
    if bad:
        print(f"    ⚠️ {name} 跳过 {bad} 行坏数据")
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cumulative: list[dict] = []
    for name, parts in ARMS:
        added = []
        detail = {}
        for bucket, mult in parts:
            got = load(bucket) * mult
            added.extend(got)
            detail[bucket] = len(got)
        cumulative = cumulative + added
        path = OUT / f"{name}.json"
        path.write_text(json.dumps({"sft": cumulative}, ensure_ascii=False), encoding="utf-8")
        print(f"  {name}: +{len(added):,} → 累计 {len(cumulative):,} · "
              f"{path.stat().st_size / 1e6:.1f} MB · {detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
