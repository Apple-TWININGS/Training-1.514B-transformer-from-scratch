# -*- coding: utf-8 -*-
"""dl_code / dl_code2 质检：采样解码，看语言、代码特征、重复、脏字符（2026-11-14 21:40）"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import re
import unicodedata

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
ROOT = pathlib.Path("/root/autodl-tmp/corpus-v21")
BUCKETS = ["dl_code", "dl_code2"]
NWIN, WIN = 150, 2048

CODE_PAT = re.compile(
    r"\b(def |class |import |from \w+ import|return |function |public |private |void |"
    r"const |let |var |package |#include|SELECT |printf|console\.log|=>|->)")
CJK = re.compile(r"[\u4e00-\u9fff]")


def iter_bins(name: str):
    d = ROOT / name
    for f in sorted(d.glob("*.bin")):
        try:
            if f.stat().st_size > 0:
                yield f
        except OSError:
            continue


def main() -> int:
    tok = Tokenizer.from_file(TOK)
    rng = random.Random(0)
    for name in BUCKETS:
        files = list(iter_bins(name))
        if not files:
            print(f"== {name}: 没有 bin")
            continue
        arrs = []
        total = 0
        for f in files:
            a = np.memmap(f, dtype=np.uint16, mode="r")
            arrs.append(a)
            total += len(a)
        print(f"\n== {name}: {len(files)} 个 bin · {total/1e9:.3f}B token")

        stats = collections.Counter()
        samples = []
        for _ in range(NWIN):
            ai = rng.randrange(len(arrs))
            a = arrs[ai]
            if len(a) <= WIN:
                continue
            off = rng.randrange(0, len(a) - WIN)
            ids = np.asarray(a[off:off + WIN]).astype(int).tolist()
            txt = tok.decode(ids)
            if len(txt) < 200:
                stats["太短"] += 1
                continue
            cjk = len(CJK.findall(txt))
            ratio_cjk = cjk / max(1, len(txt))
            has_code = bool(CODE_PAT.search(txt))
            bad = sum(1 for ch in txt if unicodedata.category(ch) in ("Cc", "Cf") and ch not in "\n\t")
            rep = 1 - len(set(txt.split())) / max(1, len(txt.split()))
            stats["非空采样"] += 1
            stats["含代码特征"] += has_code
            stats["中文为主(>30%)"] += ratio_cjk > 0.30
            stats["英文为主(<5% CJK)"] += ratio_cjk < 0.05
            stats["脏控制字符>1%"] += bad / len(txt) > 0.01
            stats["词重复率>0.85"] += rep > 0.85
            if len(samples) < 3:
                samples.append(txt[:300].replace("\n", " ⏎ "))

        n = max(1, stats["非空采样"])
        print(f"  采样 {stats['非空采样']} 窗 × {WIN} token")
        for k in ("含代码特征", "英文为主(<5% CJK)", "中文为主(>30%)",
                  "脏控制字符>1%", "词重复率>0.85", "太短"):
            print(f"    {k:<18}{stats[k]:>4}  {stats[k]/n*100:5.1f}%")
        print("  样例：")
        for s in samples:
            print("    ·", s[:230])

        #: 跨窗重复（同一段代码反复出现）
        hashes = collections.Counter()
        for i in range(0, min(len(arrs[0]), 2_000_000), 20_000):
            h = hash(bytes(arrs[0][i:i + 2000]))
            hashes[h] += 1
        dup = sum(c - 1 for c in hashes.values() if c > 1)
        print(f"  首个 bin 的 2 万 token 抽样：重复块 {dup}/{len(hashes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
