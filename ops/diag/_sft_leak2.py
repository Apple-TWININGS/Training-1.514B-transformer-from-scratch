# -*- coding: utf-8 -*-
"""把 87 道重叠题分类：同源泄漏 / 真重复 / 短题假阳性，并区分 prompt 还是 answer 命中。"""
import json
import pathlib
from collections import Counter, defaultdict

N, GATE = 5, 0.30
BENCH = ["/root/repo/docs/bench/bench300-v3.json",
         "/root/repo/docs/bench/bench_final.json",
         "/root/repo/docs/bench/bench_100_v1.json",
         "/root/repo/docs/bench/bench_logic.json"]
SFT = "/root/autodl-tmp/sft/pair_v9.json"


def norm(s):
    return "".join(ch for ch in str(s).lower() if not ch.isspace())


def grams(s, n=N):
    s = norm(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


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
                qs.append((name, it.get("id", "?"), it["q"], it.get("dim", "")))
    elif isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, list):
                for it in v:
                    if isinstance(it, dict) and it.get("q"):
                        qs.append((name + "/" + k, it.get("id", "?"), it["q"], it.get("dim", "")))

qg = [(s, i, q, g, dim) for s, i, q, dim in qs for g in [grams(q)]]
allg = set().union(*[g for _, _, _, g, _ in qg])

d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
items = d["sft"]

best = {}
for idx, it in enumerate(items):
    gp = grams(it.get("prompt", ""))
    ga = grams(it.get("answer", ""))
    hitp, hita = gp & allg, ga & allg
    if not hitp and not hita:
        continue
    for j, (src, qid, q, g, dim) in enumerate(qg):
        ip, ia = len(g & hitp), len(g & hita)
        if not ip and not ia:
            continue
        r = max(ip, ia) / max(1, len(g))
        if r > best.get(j, (0,))[0]:
            best[j] = (r, idx, it.get("tag", "?"), ip / max(1, len(g)),
                       ia / max(1, len(g)))

rows = []
for j, (r, idx, tag, rp, ra) in best.items():
    if r < GATE:
        continue
    src, qid, q, g, dim = qg[j]
    rows.append(dict(src=src, qid=qid, q=str(q)[:70], ngram=len(g), ratio=r,
                     sft_idx=idx, tag=tag, r_prompt=rp, r_answer=ra, dim=dim))
rows.sort(key=lambda x: -x["ratio"])

print("=== 重叠 ≥%.0f%% 共 %d 题 ===" % (100 * GATE, len(rows)))
bysrc = Counter(x["src"] for x in rows)
print("按来源：", dict(bysrc))
print("按命中位置：prompt 命中 %d · answer 命中 %d"
      % (sum(1 for x in rows if x["r_prompt"] >= GATE),
         sum(1 for x in rows if x["r_answer"] >= GATE)))
short = [x for x in rows if x["ngram"] <= 10]
print("短题（5-gram ≤10，易假阳性）%d 题" % len(short))
regs = [x for x in rows if x["src"].endswith("regs")]
print("印尼法规 regs 同源泄漏 %d 题" % len(regs))

print("\n=== 分类明细 ===")
print("  %-22s %-8s %5s %5s %6s %-18s %s"
      % ("来源", "题号", "ngram", "重叠", "位置", "SFT tag", "题目"))
for x in rows:
    pos = "prompt" if x["r_prompt"] >= x["r_answer"] else "answer"
    print("  %-22s %-8s %5d %4.0f%% %6s %-18s %s"
          % (x["src"].split("/")[0], x["qid"], x["ngram"], 100 * x["ratio"],
             pos, x["tag"], x["q"][:40]))

#: 去掉 regs 与短题后的"真泄漏"
real = [x for x in rows if not x["src"].endswith("regs") and x["ngram"] > 10]
print("\n=== 剔除 regs 同源 + 短题后，真正的题目级泄漏：%d 题 ===" % len(real))
for x in real[:20]:
    print("  %.0f%% [%s %s] %s  ← SFT #%d (%s)"
          % (100 * x["ratio"], x["src"].split("/")[0], x["qid"], x["q"][:44],
             x["sft_idx"], x["tag"]))
pathlib.Path("/root/_sft_leak_detail.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
print("\n明细写出 /root/_sft_leak_detail.json")
