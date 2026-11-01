# -*- coding: utf-8 -*-
"""诊断 eq 维：N336S6 在期末 10 条 eq 上，卡在哪一组判据。"""
import collections
import json
import pathlib

BENCH = pathlib.Path("docs/bench")
rows = {}
for line in (BENCH / "n336s6" / "final_N336S6.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        rows[int(r["qid"])] = r
items = [x for x in json.loads((BENCH / "bench_final.json").read_text(encoding="utf-8"))
         if x["dim"] == "eq"]

miss = collections.Counter()
print(f"{'qid':>5s} {'字数':>4s} {'①情绪':>5s} {'②动作':>5s}  生成")
for it in items:
    g = rows.get(int(it["id"]))
    if not g:
        continue
    txt = g["text"]
    grps = it["check"]["all"]
    marks = []
    for i, grp in enumerate(grps, 1):
        hit = any(k in txt for k in grp)
        marks.append("✓" if hit else "✗")
        if not hit:
            miss[i] += 1
    print(f"{it['id']:>5d} {len(txt):>4d} {marks[0]:>5s} {marks[1]:>5s}  {txt[:70]}")
print("\n缺第 1 组（情绪词）:", miss.get(1, 0), "/", len(items))
print("缺第 2 组（具体动作）:", miss.get(2, 0), "/", len(items))
