# -*- coding: utf-8 -*-
"""SFT × bench 泄漏检查 + SFT 现状概览。

判据（与仓库既有零泄漏闸一致）：某 bench 题的 5-gram 有 ≥30% 出现在某条 SFT 样本里
=> 该题视为"见过"。
"""
import json
import pathlib
import sys
from collections import Counter

N = 5
GATE = 0.30
BENCH = ["/root/repo/docs/bench/bench300-v3.json",
         "/root/repo/docs/bench/bench_final.json",
         "/root/repo/docs/bench/bench_100_v1.json",
         "/root/repo/docs/bench/bench_logic.json"]
SFT = "/root/autodl-tmp/sft/pair_v9.json"


def norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if not ch.isspace())


def grams(s: str, n=N) -> set:
    s = norm(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


#: ── 收集 bench 题 ──
qs = []
for p in BENCH:
    f = pathlib.Path(p)
    if not f.is_file():
        continue
    d = json.loads(f.read_text(encoding="utf-8"))
    name = f.stem
    if isinstance(d, list):
        for it in d:
            if isinstance(it, dict) and it.get("q"):
                qs.append((name, it.get("id", "?"), it["q"]))
    elif isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, list):
                for it in v:
                    if isinstance(it, dict) and it.get("q"):
                        qs.append((name + "/" + k, it.get("id", "?"), it["q"]))
print("bench 题总数 = %d（%d 个卷）" % (len(qs), len({x[0].split('/')[0] for x in qs})))

qg = [(src, qid, q, grams(q)) for src, qid, q in qs]
allg = set()
for _, _, _, g in qg:
    allg |= g
print("bench 5-gram 唯一数 = %d" % len(allg))

#: ── 扫 SFT ──
print("\n加载 %s …" % SFT, flush=True)
d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
items = d["sft"] if isinstance(d, dict) else d
print("SFT 条数 = %d" % len(items), flush=True)

tags = Counter()
plen, alen = [], []
cand = []            #: (idx, 命中 n-gram 数, tag)
for i, it in enumerate(items):
    prompt = it.get("prompt", "")
    ans = it.get("answer", "")
    tags[it.get("tag", "?")] += 1
    if i < 20000:                      #: 长度分布抽 2 万条够
        plen.append(len(prompt))
        alen.append(len(ans))
    g = grams(prompt) | grams(ans)
    hit = g & allg
    if hit:
        cand.append((i, len(hit), it.get("tag", "?"), hit))
print("含 bench 5-gram 的 SFT 条数 = %d（%.3f%%）"
      % (len(cand), 100 * len(cand) / max(1, len(items))), flush=True)

#: ── 逐题算重叠比 ──
best = {}
for idx, _, tag, hit in cand:
    for j, (src, qid, q, g) in enumerate(qg):
        inter = len(g & hit)
        if not inter:
            continue
        ratio = inter / max(1, len(g))
        if ratio > best.get(j, (0, None, None))[0]:
            best[j] = (ratio, idx, tag)

leaked = [(best[j][0], qg[j][0], qg[j][1], qg[j][2], best[j][1], best[j][2])
          for j in best if best[j][0] >= GATE]
leaked.sort(reverse=True)

print("\n=== 泄漏（5-gram 重叠 ≥%.0f%%）%d 题 ===" % (100 * GATE, len(leaked)))
for r, src, qid, q, idx, tag in leaked[:25]:
    print("  %.0f%%  [%s %s] %s" % (100 * r, src, qid, str(q)[:56]))
    print("        ← SFT #%d tag=%s" % (idx, tag))

print("\n=== 部分重叠（10%%–30%%）前 10 ===")
part = [(best[j][0], qg[j][0], qg[j][1], qg[j][2], best[j][2])
        for j in best if 0.10 <= best[j][0] < GATE]
part.sort(reverse=True)
for r, src, qid, q, tag in part[:10]:
    print("  %.0f%%  [%s] %s  (tag=%s)" % (100 * r, src, str(q)[:52], tag))
print("  10%%–30%% 区间共 %d 题" % len(part))

#: ── SFT 现状 ──
plen.sort()
alen.sort()
print("\n=== SFT 现状 ===")
print("  条数 %d · tag 数 %d" % (len(items), len(tags)))
print("  字符量（粗估，prompt+answer）≈ %.1f 亿字"
      % (sum(len(it.get("prompt", "")) + len(it.get("answer", "")) for it in items[:50000])
         / 50000 * len(items) / 1e8))
print("  prompt 长度 中位 %d · p90 %d（抽 2 万）"
      % (plen[len(plen) // 2], plen[int(len(plen) * .9)]))
print("  answer 长度 中位 %d · p90 %d"
      % (alen[len(alen) // 2], alen[int(len(alen) * .9)]))
print("  top-15 tag：")
for t, c in tags.most_common(15):
    print("     %-28s %7d  %5.1f%%" % (t, c, 100 * c / len(items)))
