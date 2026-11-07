# -*- coding: utf-8 -*-
"""id_regs 精确留出：只留出被 bench regs 命中的**具体条文**，不整部法规留出。

为什么改：整部法规留出要 3,705/4,636 条 = 79.9%，等于废掉印尼法规能力。
而 bench 的题面本来就内嵌原文（开卷），只要**那一条条文**没被训练过，
"照着已记住的条文作答"这条捷径就断了 —— 成本 20–40 条。
"""
import json
import pathlib
import re
from collections import Counter

BENCH = "/root/repo/docs/bench/bench_100_v1.json"
SFT = pathlib.Path("/root/autodl-tmp/sft/pair_v9.json")
AMT_Q = pathlib.Path("/root/_sft_internal_amounts.json")
OUT = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean.json")
N = 5
REG = re.compile(r"《([^》]{2,80})》")


def norm(s):
    return "".join(ch for ch in str(s).lower() if not ch.isspace())


def grams(s, n=N):
    s = norm(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


bench = json.load(open(BENCH, encoding="utf-8"))["regs"]
d = json.loads(SFT.read_text(encoding="utf-8"))
items = d["sft"]
regs = [(i, it) for i, it in enumerate(items) if it.get("tag") == "id_regs"]

holdout = {}
for it in bench:
    g = grams(it.get("q", ""))
    scored = []
    for i, s in regs:
        sg = grams(str(s.get("answer", "")))
        if sg:
            scored.append((len(g & sg) / max(1, len(g)), i))
    scored.sort(reverse=True)
    if not scored:
        continue
    top = scored[0][0]
    #: 留出所有与最佳命中等幅度的条文（通常 1–3 条）
    for r, i in scored:
        if r >= max(0.5, top - 0.05):
            m = REG.search(str(items[i].get("prompt", "")))
            holdout[i] = (it.get("id"), it.get("topic"), round(r, 3),
                          m.group(1) if m else "?")

print("bench regs = %d · 留出条文 = %d 条（占 id_regs %d 条的 %.1f%%）"
      % (len(bench), len(holdout), len(regs), 100 * len(holdout) / len(regs)))
print("\n  %-5s %-12s %6s %-38s %s" % ("题号", "主题", "重叠", "法规", "SFT#"))
for i, (tid, topic, r, rg) in sorted(holdout.items(), key=lambda kv: -kv[1][2]):
    print("  %-5s %-12s %5.0f%% %-38s %d" % (tid, topic, 100 * r, rg[:38], i))

#: 合并两类隔离：金额条款 70 + regs 条文
amt = {x["idx"] for x in json.loads(AMT_Q.read_text(encoding="utf-8"))["quarantine"]}
drop = amt | set(holdout)
print("\n隔离合计：金额条款 %d + regs 条文 %d = %d 条（去重后）"
      % (len(amt), len(holdout), len(drop)))

kept = [it for i, it in enumerate(items) if i not in drop]
print("原集 %d -> 干净集 %d（删 %d）" % (len(items), len(kept), len(items) - len(kept)))
print("剩余 id_regs = %d 条" % sum(1 for it in kept if it.get("tag") == "id_regs"))

OUT.write_text(json.dumps({"sft": kept}, ensure_ascii=False), encoding="utf-8")
print("写出 %s（%d MB）" % (OUT, OUT.stat().st_size // (1024 * 1024)))

pathlib.Path("/root/_id_regs_holdout_exact.json").write_text(
    json.dumps({"holdout": [{"idx": i, "bench": v[0], "topic": v[1],
                             "reg": v[3], "overlap": v[2]}
                            for i, v in holdout.items()]},
               ensure_ascii=False, indent=1), encoding="utf-8")
print("清单写出 /root/_id_regs_holdout_exact.json")
