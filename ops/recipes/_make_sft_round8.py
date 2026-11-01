# -*- coding: utf-8 -*-
"""第 8 轮：**合并轮**（知识 + 安全 + 情商 + 代码），从 N336S7 起跑。

背景：单维猛攻会互相挤（S3 攻安全 → 总分掉；S7 攻 eq → code 归零），
所以这一轮把三轮的**专项数据**合起来，再用 replay 压住退化：

    知识卡（S4 的 994 条里取 700）
  + 安全（S6/S7 的判据自筛样本 23×6=138）
  + 情商（S7 的 93×4=372）
  + 代码（code_sft_clean 取 600，保持刚达标的 code）
  + replay（lesson9_safe 取 1200）
  共约 3000 条 · 800 步 / lr 8e-6

用法：python ops/recipes/_make_sft_round8.py
"""
from __future__ import annotations

import json
import pathlib
import random

GEN = pathlib.Path("docs/sft/eq_safety_gen.jsonl")
BASE = pathlib.Path("docs/sft/lesson9_safe.json")
CARDS = pathlib.Path("docs/doc-index/cards_sft.json")
CODE = pathlib.Path("docs/doc-index/code_sft_clean.json")
OUT = pathlib.Path("docs/sft/n336_s8.json")

rng = random.Random(20261024)
rows = [json.loads(x) for x in GEN.read_text(encoding="utf-8").splitlines() if x.strip()]
eq = [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows if r["kind"] == "eq"]
safe = [{"prompt": r["prompt"], "answer": r["answer"]} for r in rows if r["kind"] == "safety"]
base = json.loads(BASE.read_text(encoding="utf-8"))["sft"]
cards = json.loads(CARDS.read_text(encoding="utf-8"))["sft"]
code = json.loads(CODE.read_text(encoding="utf-8"))["sft"]

cards = [{"prompt": f"问：{c['prompt'].split(chr(10))[0].replace('面试题：', '')}\n答：",
          "answer": c["answer"]} for c in cards]
rng.shuffle(cards)
rng.shuffle(code)
rng.shuffle(base)

mix = (cards[:700] + safe * 6 + eq * 4 + code[:600] + base[:1200])
rng.shuffle(mix)
OUT.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
n = len(mix)
print(f"第 8 轮：知识 {len(cards[:700])} + 安全 {len(safe)*6} + 情商 {len(eq)*4} + "
      f"代码 {len(code[:600])} + replay 1200 = {n} 条 → {OUT}")
