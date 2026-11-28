# -*- coding: utf-8 -*-
"""合并视觉 generic 数据：allava_pairs + outdoor_negatives×2（负例占多数）。"""
from __future__ import annotations

import json
import pathlib

V = pathlib.Path("/root/autodl-tmp/from051/vlm_scene")
gen = []
for line in (V / "allava_pairs.jsonl").open(encoding="utf-8", errors="ignore"):
    line = line.strip()
    if line:
        gen.append(json.loads(line))
neg = []
for line in (V / "outdoor_negatives.jsonl").open(encoding="utf-8", errors="ignore"):
    line = line.strip()
    if line:
        neg.append(json.loads(line))
print("allava_pairs:", len(gen), "| negatives:", len(neg))
mixed = gen + neg + neg
out = V / "mixed_generic.jsonl"
out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mixed), encoding="utf-8")
print("mixed_generic:", len(mixed))
