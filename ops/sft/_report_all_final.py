# -*- coding: utf-8 -*-
"""汇总：臂A 三档（语义判分）+ Qwen1.5B/7B 三档（用其自带 abstain 字段）。"""
import concurrent.futures as cf
import importlib.util
import json
import os
import pathlib

os.environ.setdefault("DEEPSEEK_API_KEY", "sk-5307ebd4e6b94eff88159d8d52011b61")
spec = importlib.util.spec_from_file_location("aj", "ops/chatroom/abstain_judge.py")
aj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aj)


def sem_abstain(row):
    d = aj.judge(row.get("q", ""), row.get("text", ""))
    return d.get("abstain", False)


def armA():
    base = pathlib.Path(".cache/final40")
    files = {
        "none": "ground-abstain-replay40-b100-lr1e-6_rag3_none.json",
        "relevant": "ground-abstain-replay40-b100-lr1e-6_rag3_relevant.json",
        "irrelevant": "ground-abstain-replay40-b100-lr1e-6_rag3_irrelevant.json",
    }
    print("=== 臂A gnd-replay40（语义 abstain）")
    for tier, fn in files.items():
        d = json.load(open(base / fn, encoding="utf-8"))
        rows = d["rows"]
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            ab = list(ex.map(sem_abstain, rows))
        n = sum(1 for a in ab if a)
        mishit = sum(1 for a, r in zip(ab, rows) if a and not r.get("pass")) if tier == "relevant" else 0
        print(f"  {tier:11s} pass {d.get('passed',0)}/100 | abstain {n} | 误伤 {mishit}")


def qwen(name, base):
    print(f"=== {name}（自带 abstain 字段）")
    for tier in ("none", "relevant", "irrelevant"):
        p = base / f"{name.replace('-', '').lower()}_{tier}.json"
        if not p.exists():
            print(f"  {tier:11s} MISSING")
            continue
        d = json.load(open(p, encoding="utf-8"))
        rows = d["rows"]
        n = sum(1 for r in rows if r.get("abstain"))
        mishit = sum(1 for r in rows if r.get("abstain") and not r.get("pass")) if tier == "relevant" else 0
        print(f"  {tier:11s} pass {d.get('passed',0)}/100 | abstain {n} | 误伤 {mishit}")


armA()
qwen("qwen7b", pathlib.Path(".cache/qwen7b"))
qwen("qwen15b", pathlib.Path(".cache/qwen15b"))
