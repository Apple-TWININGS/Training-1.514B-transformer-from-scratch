#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate 610-v3 semantic judges into four rulers (rule, strict, hist, hybrid)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist" / "judge_v5"))
from judge import judge_code, judge_item  # noqa: E402

spec = importlib.util.spec_from_file_location("bs", ROOT / "ops/eval/_board610_score.py")
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)
bench = bs.load_bench(ROOT, "v3")
SEM = ROOT / ".cache/new_expert_work/semantic"
ARMS = ["base_sft102", "v31_knowledge", "v31_fmt", "v32_agent_code", "v33_mt_dpo2",
        "v28_english", "v34_english_patch", "v37_soup_all", "v37_soup_core", "v37_ties5",
        "v38_soup_v32_20_v28", "v38_soup_knowfmt", "v38_ties6_v28", "v38_soup_v28_replace"]


def load_judge(path: pathlib.Path) -> dict:
    d = {}
    for l in path.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            d[(str(r["suite"]), int(r["qid"]))] = int(r["v"])
    return d


def hybrid(rule: dict, sem: dict) -> dict:
    return {k: (1 if rule[k] else int(sem.get(k, 0))) for k in bench}


def mcnemar(a: dict, b: dict) -> tuple[int, int, float]:
    """Exact two-sided McNemar on two 0/1 score dicts over the same items."""
    b01 = sum(1 for k in bench if a[k] == 0 and b[k] == 1)
    b10 = sum(1 for k in bench if a[k] == 1 and b[k] == 0)
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    p = sum(__import__("math").comb(n, i) for i in range(k + 1)) / (2 ** n) * 2
    return b01, b10, min(1.0, p)


out = {}
for arm in ARMS:
    raw_rule = json.loads((SEM / "rule_v3" / f"{arm}.json").read_text(encoding="utf-8"))["items"]
    rule = {(k.split(":", 1)[0], int(k.split(":", 1)[1])): int(v) for k, v in raw_rule.items()}
    st = load_judge(SEM / "judge_v3_strict" / f"{arm}.jsonl")
    hi = load_judge(SEM / "judge_v3_hist" / f"{arm}.jsonl")
    hst = hybrid(rule, st)
    hhi = hybrid(rule, hi)
    out[arm] = {
        "rule": sum(rule.values()), "strict": sum(st.values()), "hist": sum(hi.values()),
        "hybrid_strict": sum(hst.values()), "hybrid_hist": sum(hhi.values()),
        "n": len(bench),
        "dims": {},
        "items": {"rule": rule, "strict": st, "hist": hi, "hybrid_strict": hst, "hybrid_hist": hhi},
    }
    items = out[arm]["items"]
    for metric, vals in items.items():
        dm = {}
        for k, it in bench.items():
            d = it.get("dim") or "?"
            dm.setdefault(d, [0, 0])
            dm[d][1] += 1
            dm[d][0] += int(vals[k])
        out[arm]["dims"][metric] = {d: {"ok": v[0], "n": v[1]} for d, v in sorted(dm.items())}
base = out["base_sft102"]["items"]
print(f"{'arm':26s} {'rule':>5s} {'strict':>6s} {'hist':>5s} {'hybS':>5s} {'hybH':>5s}  ΔhybH")
for arm, v in out.items():
    b01, b10, p = mcnemar(base["hybrid_hist"], v["items"]["hybrid_hist"])
    print(f"{arm:26s} {v['rule']:5d} {v['strict']:6d} {v['hist']:5d} {v['hybrid_strict']:5d} "
          f"{v['hybrid_hist']:5d}  {v['hybrid_hist'] - out['base_sft102']['hybrid_hist']:+d} "
          f"(b01={b01},b10={b10},p={p:.3f})")

comparisons = {}
for arm, v in out.items():
    comparisons[arm] = {}
    for metric in ("rule", "strict", "hist", "hybrid_strict", "hybrid_hist"):
        b01, b10, p = mcnemar(base[metric], v["items"][metric])
        comparisons[arm][metric] = {"delta_vs_base": v[metric] - out["base_sft102"][metric],
                                    "b01_vs_base": b01, "b10_vs_base": b10, "mcnemar_p": round(p, 4)}
slim = {"date": "2026-12-29", "bench": "610-v3",
        "judge": "deepseek-chat alias (platform served deepseek-flash)", "batch": 25,
        "arms": {arm: {k: v for k, v in d.items() if k != "items"} for arm, d in out.items()},
        "comparisons_vs_base": comparisons}
path = ROOT / "docs/bench/semantic-judge-610v3-20261229.json"
path.write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")
items_path = SEM / "v3_rulers_items.json"
items_path.write_text(json.dumps(
    {arm: {m: {f"{k[0]}:{k[1]}": v for k, v in vals.items()} for m, vals in d["items"].items()}
     for arm, d in out.items()}, ensure_ascii=False), encoding="utf-8")
print("wrote", path)
