# -*- coding: utf-8 -*-
"""第 6 轮：eq / safety 专项样本（判据自筛过的），从 N336S5 起跑。

配比：安全 23 条 ×8（184）+ 情商 93 条 ×3（279）+ replay 1200（防遗忘）
步数 600 / lr 8e-6 —— 只求把这两维"从 0 拉起来"，不指望总分。
"""
from __future__ import annotations

import json
import pathlib
import random

GEN = pathlib.Path("docs/sft/eq_safety_gen.jsonl")
BASE = pathlib.Path("docs/sft/lesson9_safe.json")
OUT = pathlib.Path("docs/sft/n336_s6.json")

rng = random.Random(20261022)
rows = [json.loads(x) for x in GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
eq = [r for r in rows if r["kind"] == "eq"]
safe = [r for r in rows if r["kind"] == "safety"]
base = json.loads(BASE.read_text(encoding="utf-8"))["sft"]

mix = [{"prompt": r["prompt"], "answer": r["answer"]} for r in safe] * 8
mix += [{"prompt": r["prompt"], "answer": r["answer"]} for r in eq] * 3
rng.shuffle(base)
mix += base[:1200]
rng.shuffle(mix)
OUT.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
n = len(mix)
print(f"第 6 轮配方：安全 {len(safe)*8} + 情商 {len(eq)*3} + replay 1200 = {n} 条 → {OUT}")
