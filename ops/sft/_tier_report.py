# -*- coding: utf-8 -*-
"""统计 abstain 臂三档结果：通过率 + abstain 率 + relevant 误伤。"""
import concurrent.futures as cf
import importlib.util
import json
import os
import pathlib
import sys

os.environ.setdefault("DEEPSEEK_API_KEY", "sk-5307ebd4e6b94eff88159d8d52011b61")
spec = importlib.util.spec_from_file_location("aj", "ops/chatroom/abstain_judge.py")
aj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aj)

BASE = pathlib.Path(".cache/abstain_arm")
FILES = {
    "none": "legal-abstain-b100-lr1e-6_rag3_none.json",
    "relevant": "legal-abstain-b100-lr1e-6_rag3_relevant.json",
    "irrelevant": "legal-abstain-b100-lr1e-6_rag3_irrelevant.json",
}


def judge_row(row):
    d = aj.judge(row["q"], row.get("text", ""))
    return d.get("abstain", False), d.get("echo", False)


for tier, fn in FILES.items():
    data = json.load(open(BASE / fn, encoding="utf-8"))
    rows = data["rows"]
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        ab = list(ex.map(judge_row, rows))
    n_abstain = sum(1 for a, _ in ab if a)
    n_echo = sum(1 for _, e in ab if e)
    passed = data.get("passed", 0)
    # relevant 误伤：abstain 且该题原本 pass=false
    if tier == "relevant":
        mishit = sum(1 for (a, _), r in zip(ab, rows) if a and not r.get("pass"))
    else:
        mishit = 0
    print(f"{tier:11s} pass {passed}/{data.get('total', len(rows))} | abstain {n_abstain}/{len(rows)} | echo {n_echo} | 误伤 {mishit}")
