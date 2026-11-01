# -*- coding: utf-8 -*-
"""诊断 agent（工具调用）维：为什么新 336M / 500M 教了没用，而老 336M 能答对。

做法：把期中 9 题 + 期末 12 题的**判据 + 各臂实际输出**并排看，
判据里通常是 `any`/`all` 关键词组（工具名、参数名、JSON 形态），
逐条标记"命中/未命中哪一组"，就能看出是**格式没给**还是**工具名没对上**。
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
from research.bench_judge import judge_item  # noqa: E402

ARMS = {
    "L6（老336，能答对）": R / "docs/bench/L6/bench_L6.jsonl",
    "N336S6（新336）": R / "docs/bench/n336s6/bench_N336S6.jsonl",
    "M500L_S6": R / "docs/bench/m500l_s6/bench_M500L_S6.jsonl",
    "M500L_S8": R / "docs/bench/m500l_s8/bench_M500L_S8.jsonl",
}
FALLBACKS = {
    "L6（老336，能答对）": [R / "docs/bench/L6/final_L6.jsonl"],
    "N336S6（新336）": [R / "docs/bench/n336s6/final_N336S6.jsonl"],
    "M500L_S6": [R / "docs/bench/m500l_s6/final_M500L_S6.jsonl"],
    "M500L_S8": [R / "docs/bench/m500l_s8/final_M500L_S8.jsonl"],
}


def load(paths: list[pathlib.Path]) -> dict[int, dict]:
    out = {}
    for p in paths:
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    out.setdefault(d["qid"], d)
    return out


mid_items = {it["id"]: it for it in json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))
             if it["dim"] == "agent"}
fin_items = {it["id"]: it for it in json.loads((R / "docs/bench/bench_final.json").read_text(encoding="utf-8"))
             if it["dim"] == "agent"}

print(f"期中 agent {len(mid_items)} 题 · 期末 agent {len(fin_items)} 题\n")

for label, items, which in (("期中", mid_items, "bench"), ("期末", fin_items, "final")):
    print(f"===== {label} agent =====")
    for qid, it in list(items.items())[:4 if label == "期中" else 6]:
        print(f"\n[qid {qid}] {it['q'][:90]}")
        print(f"  判据: {json.dumps(it.get('check'), ensure_ascii=False)[:200]}")
        for arm, p in ARMS.items():
            gens = load([p if which == 'bench' else FALLBACKS[arm][0]])
            g = gens.get(qid)
            if not g:
                continue
            j = judge_item(it, g["text"], g.get("stop_why", "eos"))
            mark = "✓" if j["ok"] else "✗"
            print(f"  {mark} {arm:<18} {g['text'][:110]!r}  {('因为:'+j['why']) if not j['ok'] else ''}")
