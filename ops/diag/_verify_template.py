# -*- coding: utf-8 -*-
"""核对「模板密度」分析的数字，并测「行级去重」规则的杀伤面。

关键要测两件事：
  1) 它报的模板命中率能不能复现
  2) 它提的规则「块内同一行≥3 次就丢整块」会丢掉多少**合法的**代码块
"""
import pathlib
import random
import re

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tok65k/tokenizer.json"
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
PROFS = ["ind", "annual_report", "code_plus", "md_code", "code_sc",
         "judgement_zh", "cot_math", "ultrafine_zh"]
NB, BLOCK, SEED = 300, 1024, 20261107
PAT = {
    "jawaban": re.compile(r"\bJawaban\b", re.I),
    "pertanyaan": re.compile(r"\bPertanyaan\b", re.I),
    "terima_kasih": re.compile(r"terima\s+kasih", re.I),
    "保留意见": re.compile(r"保留意见"),
    "#include": re.compile(r"^\s*#include", re.M),
    "谢谢各位": re.compile(r"谢谢各位"),
}

tk = Tokenizer.from_file(TOK)


def shards_of(p):
    for root in (NEW, V20):
        d = root / p
        if d.is_dir():
            ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > (1 << 20)]
            if ss:
                return ss
    return []


print("块 = %d token · 每 profile %d 块 · 种子 %d\n" % (BLOCK, NB, SEED))
print("  %-16s %8s %8s %8s %10s %10s %12s %12s" %
      ("profile", "jawaban", "terima", "保留意见", "#include", "重行>30%",
       "丢块(行≥3次)", "丢块(连≥3行)"))

for p in PROFS:
    ss = shards_of(p)
    if not ss:
        print("  %-16s 无分片" % p)
        continue
    rng = random.Random(SEED)
    cnt = {k: 0 for k in PAT}
    n = 0
    dup30 = 0
    drop_any3 = 0
    drop_run3 = 0
    for _ in range(NB):
        sh = rng.choice(ss)
        sz = sh.stat().st_size // 2
        if sz <= BLOCK + 2:
            continue
        off = rng.randrange(0, sz - BLOCK - 1)
        mm = np.memmap(sh, dtype=np.uint16, mode="r")
        ids = [int(x) for x in np.asarray(mm[off:off + BLOCK], dtype=np.int64)
               if x not in (0, 1)]
        del mm
        if len(ids) < 256:
            continue
        txt = tk.decode(ids)
        n += 1
        for k, pat in PAT.items():
            if pat.search(txt):
                cnt[k] += 1
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if len(lines) >= 5:
            from collections import Counter
            c = Counter(lines)
            rep = sum(v for v in c.values() if v > 1)
            if rep / len(lines) > 0.30:
                dup30 += 1
            #: 规则 A（它提的）：任意一行出现 ≥3 次就丢整块
            if any(v >= 3 for v in c.values()):
                drop_any3 += 1
            #: 规则 B（温和版）：同一行连续出现 ≥3 次才丢
            run = best = 1
            for a, b in zip(lines, lines[1:]):
                run = run + 1 if a == b else 1
                best = max(best, run)
            if best >= 3:
                drop_run3 += 1
    def pct(x):
        return "%.1f%%" % (100 * x / max(1, n))
    print("  %-16s %8s %8s %8s %10s %10s %12s %12s"
          % (p, pct(cnt["jawaban"]), pct(cnt["terima_kasih"]), pct(cnt["保留意见"]),
             pct(cnt["#include"]), pct(dup30), pct(drop_any3), pct(drop_run3)))
