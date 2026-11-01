# -*- coding: utf-8 -*-
"""S10 = S9 的全部数据 + 400 条工具调用样本（专治模板回声与工具坍缩）。

S9 的数据（3145 条）已经在 `n336_s9.json`；这里只多拼一块 400 条工具样本。
"""
from __future__ import annotations

import json
import pathlib
import random

R = pathlib.Path(".")
S9 = R / "docs/sft/n336_s9.json"
TOOL = R / "docs/sft/tool_gen.jsonl"
OUT = R / "docs/sft/n336_s10.json"

rng = random.Random(20261026)
mix = json.loads(S9.read_text(encoding="utf-8"))["sft"]
tool = [json.loads(x) for x in TOOL.read_text(encoding="utf-8").splitlines() if x.strip()]
mix = mix + tool
rng.shuffle(mix)
OUT.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
print(f"S10：S9 {len(mix)-len(tool)} + 工具 {len(tool)} = {len(mix)} 条 → {OUT}")
