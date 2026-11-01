# -*- coding: utf-8 -*-
"""造「修复轮」数据：把 S9 冲掉的 eq / creative / 人设 找回来，同时不碰 reasoning/code。

S9（1000 步 / lr 8e-6）的问题不是起点（它本来就从 S8 起跑），而是**步子太大**：
reasoning 4→11，但 eq 6→0、creative 17→6 全被冲掉了。

修复轮 = 少量、低 lr、**只喂被冲掉的那几类**：
    eq（判据自筛 93 条 ×3）+ 安全 184 + 人设/故事 400 + replay 600
"""
from __future__ import annotations

import json
import pathlib
import random

R = pathlib.Path(".")
GEN = R / "docs/sft/eq_safety_gen.jsonl"
BASE = R / "docs/sft/lesson9_safe.json"
OUT = R / "docs/sft/n336_repair.json"

rng = random.Random(20261028)
rows = [json.loads(x) for x in GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
eq = [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows if r["kind"] == "eq"]
safe = [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows if r["kind"] == "safety"]
base = json.loads(BASE.read_text(encoding="utf-8"))["sft"]
rng.shuffle(base)

mix = eq * 3 + safe * 8 + base[:400] + base[400:1000]
rng.shuffle(mix)
OUT.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
print(f"修复轮：eq {len(eq)*3} + 安全 {len(safe)} + 人设/故事 400 + replay 600 = {len(mix)} 条 → {OUT}")
