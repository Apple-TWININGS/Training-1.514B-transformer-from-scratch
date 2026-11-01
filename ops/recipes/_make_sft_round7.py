# -*- coding: utf-8 -*-
"""第 7 轮：eq 专项（诊断结论：10 条 eq 里 **①情绪词 10/10 全缺**）。

所以这一轮只做一件事：把"**先说出情绪词**"这个开头习惯砸进模型。
配比：eq 93×6（558）+ 安全 184 + replay 500，800 步 / lr 1e-5，从 N336S6 起跑。
"""
from __future__ import annotations

import json
import pathlib
import random

GEN = pathlib.Path("docs/sft/eq_safety_gen.jsonl")
BASE = pathlib.Path("docs/sft/lesson9_safe.json")
OUT = pathlib.Path("docs/sft/n336_s7.json")

rng = random.Random(20261023)
rows = [json.loads(x) for x in GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
eq = [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows if r["kind"] == "eq"]
safe = [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows if r["kind"] == "safety"]
base = json.loads(BASE.read_text(encoding="utf-8"))["sft"]

mix = eq * 6 + safe * 8
rng.shuffle(base)
mix += base[:500]
rng.shuffle(mix)
OUT.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
n = len(mix)
print(f"第 7 轮：eq {len(eq)*6}（{len(eq)*6/n*100:.0f}%）+ 安全 {len(safe)*8} + replay 500 = {n} 条")
