# -*- coding: utf-8 -*-
"""查 M500L_S10 在期中为什么排到第 14：creative / eq / code 三维各抽 5 条失败样本，
并对比 S8（creative 17/30）看是**答法**问题还是**判据/长度**问题。"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
from research.bench_judge import judge_item, trained_qids  # noqa: E402

mid = {it["id"]: it for it in json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
core = {q: it for q, it in mid.items() if q not in trained_qids()}


def load(rel: str) -> dict[int, dict]:
    d = {}
    for line in pathlib.Path(rel).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            d.setdefault(r["qid"], r)
    return {q: r for q, r in d.items() if q in core}


s10 = load(R / "docs/bench/m500l_s10/bench_M500L_S10.jsonl")
s8 = load(R / "docs/bench/m500l_s8/bench_M500L_S8.jsonl")

for dim in ("creative", "eq", "code"):
    qs = [q for q in core if core[q]["dim"] == dim and q in s10]
    print(f"\n===== {dim}（S10 命中 {sum(1 for q in qs if judge_item(core[q], s10[q]['text'], s10[q].get('stop_why','eos'))['ok'])}/{len(qs)}）=====")
    shown = 0
    for q in qs:
        j = judge_item(core[q], s10[q]["text"], s10[q].get("stop_why", "eos"))
        if j["ok"]:
            continue
        shown += 1
        it = core[q]
        print(f"\n[{shown}] qid={q} · {it['q'][:80]}")
        print(f"    判据: {json.dumps(it.get('check'), ensure_ascii=False)[:150]} · max_tok={it.get('max_tok')}")
        print(f"    S10（{len(s10[q]['text'])}字, {s10[q].get('stop_why')}）: {s10[q]['text'][:150]}")
        if q in s8:
            j8 = judge_item(core[q], s8[q]["text"], s8[q].get("stop_why", "eos"))
            print(f"    S8  {'✓' if j8['ok'] else '✗'}（{len(s8[q]['text'])}字）: {s8[q]['text'][:120]}")
        else:
            print("    S8: （这题没跑）")
        if shown >= 5:
            break

print("\n=== 长度分布（stop_why=eos 的比例 / 平均字数）===")
for name, d in (("S10", s10), ("S8", s8)):
    c = collections.Counter(r.get("stop_why") for r in d.values())
    avg = sum(len(r["text"]) for r in d.values()) / max(1, len(d))
    print(f"  {name}: {dict(c)} · 平均 {avg:.0f} 字")
