# -*- coding: utf-8 -*-
"""抽失败样本：M500L_S8 在 reasoning / code 两维各 5 条，看判据为什么判错。

判据细节比"答得对不对"更值钱：很多失败是**格式/关键词没覆盖**，不是不会。
"""
from __future__ import annotations

import json
import pathlib
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
from research.bench_judge import judge_item  # noqa: E402

items = {it["id"]: it for it in json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
gens = {}
for line in (R / "docs/bench/m500l_s8/bench_M500L_S8.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        d = json.loads(line)
        gens[d["qid"]] = d

for dim in ("reasoning", "code"):
    print(f"\n{'='*20} {dim} 失败样本 {'='*20}")
    shown = 0
    for qid, g in gens.items():
        it = items.get(qid)
        if not it or it["dim"] != dim:
            continue
        j = judge_item(it, g["text"], g.get("stop_why", "eos"))
        if j["ok"]:
            continue
        shown += 1
        ck = it.get("check") or {}
        print(f"\n[{shown}] qid={qid} · 题面（{len(it['q'])} 字）: {it['q'][:110]}")
        print(f"    max_tok={it.get('max_tok')} · 判据: {json.dumps(ck, ensure_ascii=False)[:220]}")
        print(f"    模型输出（{len(g['text'])} 字，停因 {g.get('stop_why')}）: {g['text'][:220]}")
        print(f"    判错理由: {j.get('why')}")
        if shown >= 5:
            break
