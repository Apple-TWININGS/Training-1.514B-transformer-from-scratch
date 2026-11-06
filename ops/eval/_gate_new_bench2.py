# -*- coding: utf-8 -*-
"""新 bench 的泄漏闸 v2：用**最长公共子串**而不是 5-gram 重叠率。

为什么换：中文短问句高度模板化（"…是什么？"、"…的主要区别是什么？"、"…有哪些？"），
5-gram 重叠率会被套话撑到 30-40%，产生大量假阳性。实测把 I15"I…第一步应该做什么？"
判成 33% 泄漏，而真正共享的只有"第一步应该做什么"这 8 个字。

判据：与任意 SFT 条目的**最长公共子串 ≥ 12 字**才算泄漏（套话一般 ≤8 字）。
候选先用 5-gram 交集快速筛，再在候选上算 LCS，避免 583k×30 的全量比较。

用法：python _gate_new_bench2.py /path/to/bench.json [阈值]
"""
import json
import pathlib
import sys

N = 5
LCS_TH = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SFT = "/root/autodl-tmp/sft/pair_v9.json"
path = sys.argv[1] if len(sys.argv) > 1 else "/root/repo/ops/eval/bench_ind_v1.json"


def norm(s):
    return "".join(ch for ch in str(s).lower() if not ch.isspace())


def grams(s, n=N):
    s = norm(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


def lcs_len(a, b, cap=200):
    """a、b 的最长公共子串长度（b 是长文本，用滚动字典，避免 O(n*m)）"""
    a = norm(a)[:cap]
    b = norm(b)
    best, span = 0, (0, 0)
    for i in range(len(a)):
        for j in range(i + best + 1, len(a) + 1):
            sub = a[i:j]
            if sub in b:
                if j - i > best:
                    best, span = j - i, (i, j)
            else:
                break
    return best, a[span[0]:span[1]]


items = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
qg = [(it.get("id", "?"), it.get("q", ""), grams(it.get("q", "")), it) for it in items]
allg = set().union(*[g for _, _, g, _ in qg])
print("新题 %d 道 · 阈值：最长公共子串 ≥ %d 字" % (len(items), LCS_TH))

d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
print("扫 pair_v9（%d 条）…" % len(d["sft"]), flush=True)

cands = {i: [] for i in range(len(qg))}
for idx, s in enumerate(d["sft"]):
    g = grams(s.get("prompt", "")) | grams(s.get("answer", ""))
    if not (g & allg):
        continue
    for i, (qid, q, qs, _) in enumerate(qg):
        if qs & g:
            cands[i].append(idx)

print("\n  %-5s %-6s %6s %-16s %s" % ("id", "层级", "LCS", "命中 tag", "题目 / 命中片段"))
bad = []
for i, (qid, q, qs, it) in enumerate(qg):
    best, span, hit_tag, hit_idx = 0, "", None, None
    for idx in cands[i]:
        s = d["sft"][idx]
        for txt in (s.get("prompt", ""), s.get("answer", "")):
            n, sp = lcs_len(q, txt)
            if n > best:
                best, span, hit_tag, hit_idx = n, sp, s.get("tag"), idx
    flag = "🔴" if best >= LCS_TH else ("·" if best >= 8 else " ")
    print("  %-5s %-6s %4d字 %-16s %s %s"
          % (qid, it.get("tier", ""), best, hit_tag or "-", flag, q[:38]))
    if best >= 8:
        print("        命中片段：「%s」 ← SFT #%s (%s)" % (span, hit_idx, hit_tag))
    if best >= LCS_TH:
        bad.append(qid)

print("\n结论：%d 道超阈值（LCS ≥ %d 字），共 %d 道" % (len(bad), LCS_TH, len(qg)))
if bad:
    print("需处理：", bad)
sys.exit(1 if bad else 0)
