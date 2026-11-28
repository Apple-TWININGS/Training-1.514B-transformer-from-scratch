# -*- coding: utf-8 -*-
"""统计 legal-abstain-v2 三档：通过 + abstain + 误伤（语义判分）。"""
import concurrent.futures as cf
import importlib.util
import json
import os
import pathlib

os.environ.setdefault("DEEPSEEK_API_KEY", "sk-5307ebd4e6b94eff88159d8d52011b61")
spec = importlib.util.spec_from_file_location("aj", "ops/chatroom/abstain_judge.py")
aj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aj)

BASE = pathlib.Path(".cache/layerft4")
FILES = {
    "none": "layerft4-ground-abstain-b100-lr5e-6_rag3_none.json",
    "relevant": "layerft4-ground-abstain-b100-lr5e-6_rag3_relevant.json",
    "irrelevant": "layerft4-ground-abstain-b100-lr5e-6_rag3_irrelevant.json",
}


def judge_row(row):
    d = aj.judge(row["q"], row.get("text", ""))
    return d.get("abstain", False), d.get("echo", False)


for tier, fn in FILES.items():
    data = json.load(open(BASE / fn, encoding="utf-8"))
    rows = data["rows"]
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        ab = list(ex.map(judge_row, rows))
    n_ab = sum(1 for a, _ in ab if a)
    n_echo = sum(1 for _, e in ab if e)
    passed = data.get("passed", 0)
    if tier == "relevant":
        mishit = sum(1 for (a, _), r in zip(ab, rows) if a and not r.get("pass"))
    else:
        mishit = 0
    print(f"{tier:11s} pass {passed}/{data.get('total', len(rows))} | abstain {n_ab}/{len(rows)} | echo {n_echo} | 误伤 {mishit}")
