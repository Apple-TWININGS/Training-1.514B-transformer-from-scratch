# -*- coding: utf-8 -*-
"""新 bench 的 5-gram 闸：逐题算与 pair_v9 的最大重叠率，>10% 就标红。

用法：python _gate_new_bench.py /path/to/bench.json
"""
import json
import pathlib
import sys

N = 5
TH = 0.10
SFT = "/root/autodl-tmp/sft/pair_v9.json"
path = sys.argv[1] if len(sys.argv) > 1 else "/root/repo/ops/eval/bench_ind_v1.json"


def norm(s):
    return "".join(ch for ch in str(s).lower() if not ch.isspace())


def grams(s, n=N):
    s = norm(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


items = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
qg = []
for it in items:
    q = it.get("q", "")
    qg.append((it.get("id", "?"), q, grams(q), it.get("want", "")))
allg = set().union(*[g for _, _, g, _ in qg])
print("新题 %d 道 · 5-gram 合计 %d" % (len(items), len(allg)))

d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
print("扫 pair_v9（%d 条）…" % len(d["sft"]), flush=True)

best = {i: (0.0, None, None) for i in range(len(qg))}
for idx, s in enumerate(d["sft"]):
    g = grams(s.get("prompt", "")) | grams(s.get("answer", ""))
    if not (g & allg):
        continue
    for i, (qid, q, qs, _) in enumerate(qg):
        inter = len(qs & g)
        if not inter:
            continue
        r = inter / max(1, len(qs))
        if r > best[i][0]:
            best[i] = (r, idx, s.get("tag"))

print("\n  %-5s %-8s %6s %-18s %s" % ("id", "层级", "重叠", "命中 SFT tag", "题目"))
bad = 0
for i, (qid, q, qs, _) in enumerate(qg):
    r, idx, tag = best[i]
    mark = "🔴" if r > TH else ("·" if r > 0.03 else " ")
    if r > TH:
        bad += 1
    print("  %-5s %-8s %5.0f%% %-18s %s %s"
          % (qid, items[i].get("tier", ""), 100 * r, tag or "-", mark, q[:40]))
    if idx is not None and r > 0.03:
        print("        ← SFT #%d: %s" % (idx, str(d["sft"][idx].get("prompt"))[:100]))

print("\n结论：%d 道超阈值（>%.0f%%），%d 道合计" % (bad, 100 * TH, len(qg)))
sys.exit(1 if bad else 0)
