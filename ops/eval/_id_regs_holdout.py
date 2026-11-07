# -*- coding: utf-8 -*-
"""id_regs 留出方案：找出 bench regs 20 题用到的法规，整部从 SFT 留出。

逻辑：
  1) 对每条 bench regs 题，在 SFT 的 id_regs 里找"原文最接近"的那条（5-gram 重叠）；
  2) 从命中的 SFT 题面里取出法规号（《UU No. 7/1989》这类）；
  3) 汇总法规集合，统计各法规在 SFT 里的条目数与总条数；
  4) 输出留出清单（整部法规留出，保证 bench 的原文是模型没见过的）。
"""
import json
import pathlib
import re
from collections import Counter, defaultdict

BENCH = "/root/repo/docs/bench/bench_100_v1.json"
SFT = "/root/autodl-tmp/sft/pair_v9.json"
N = 5


def norm(s):
    return "".join(ch for ch in str(s).lower() if not ch.isspace())


def grams(s, n=N):
    s = norm(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


REG = re.compile(r"《([^》]{2,80})》")
bench = json.load(open(BENCH, encoding="utf-8"))["regs"]
print("bench regs =", len(bench))

d = json.loads(pathlib.Path(SFT).read_text(encoding="utf-8"))
regs = [(i, it) for i, it in enumerate(d["sft"]) if it.get("tag") == "id_regs"]
print("SFT id_regs =", len(regs), flush=True)

#: 每部法规的条目索引
by_reg = defaultdict(list)
for i, it in regs:
    m = REG.search(str(it.get("prompt", "")))
    by_reg[m.group(1) if m else "（无法规号）"].append(i)
print("SFT 里出现的法规部数 =", len(by_reg))

#: 逐题找最接近的 SFT 条目
matched = []
for it in bench:
    g = grams(it.get("q", ""))
    best, best_i = 0.0, None
    for i, s in regs:
        sg = grams(str(s.get("answer", "")))
        if not sg:
            continue
        r = len(g & sg) / max(1, len(g))
        if r > best:
            best, best_i = r, i
    if best_i is None:
        matched.append((it.get("id"), it.get("topic"), 0.0, None, "（未命中）"))
        continue
    m = REG.search(str(d["sft"][best_i].get("prompt", "")))
    matched.append((it.get("id"), it.get("topic"), best, best_i,
                    m.group(1) if m else "（无法规号）"))

print("\n  %-5s %-12s %6s %-40s %s" % ("id", "topic", "重叠", "匹配到的法规", "SFT#"))
for tid, topic, r, idx, rg in matched:
    print("  %-5s %-12s %5.0f%% %-40s %s" % (tid, topic, 100 * r, rg[:40], idx))

used = Counter(rg for _, _, r, _, rg in matched if r > 0.30)
print("\n=== 需留出的法规（重叠>30% 的匹配）===")
tot = 0
for rg, c in used.most_common():
    n = len(by_reg.get(rg, []))
    tot += n
    print("  %-46s 命中 %2d 题 · SFT 内该法规 %4d 条" % (rg[:46], c, n))
print("\n合计需从 SFT 留出 %d 条 / %d 条 id_regs（%.1f%%）"
      % (tot, len(regs), 100 * tot / max(1, len(regs))))

hold = sorted({i for rg in used for i in by_reg.get(rg, [])})
out = {"regulations": list(used), "holdout_idx": hold,
       "n_holdout": len(hold), "n_id_regs": len(regs)}
pathlib.Path("/root/_id_regs_holdout.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("清单写出 /root/_id_regs_holdout.json")
