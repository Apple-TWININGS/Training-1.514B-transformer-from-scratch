# -*- coding: utf-8 -*-
"""在 002 的语料里查这些 MNBVC 源片段是否已入库（2026-11-13）

对每个候选 profile：解码前 N 个 bin 的若干窗口（合计约 2000 万 token），
统计探针片段的命中率。
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

import numpy as np

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
ROOT = "/root/autodl-tmp"
PROFILES = [
    "corpus-v21/mnbvc_clean", "corpus-v21/dl_wiki_zh", "corpus-v21/dl_en",
    "corpus-v21/annual_report", "corpus-v21/novel", "corpus-v21/books_v5",
    "corpus-v21/dl_code", "corpus-v21/megamath",
]
WINDOW = 4_000_000          #: 每个 profile 解码多少 token 用来比对


def main():
    probes = json.load(open(sys.argv[1], encoding="utf-8"))
    keys = [(cat, s) for cat, items in probes.items() for s in items]
    print(f"探针 {len(keys)} 条", flush=True)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)

    for prof in PROFILES:
        d = os.path.join(ROOT, prof)
        if not os.path.isdir(d):
            continue
        files = sorted(glob.glob(os.path.join(d, "*.bin")))
        if not files:
            continue
        text = []
        got = 0
        for f in files:
            data = np.memmap(f, dtype=np.uint16, mode="r")
            take = min(len(data), WINDOW - got)
            if take <= 0:
                break
            text.append(tok.decode(np.asarray(data[:take]).tolist()))
            got += take
            if got >= WINDOW:
                break
        blob = "".join(text).replace("\n", "").replace(" ", "")
        #: 命中统计（按类别）
        hit = collections.Counter()
        tot = collections.Counter()
        for cat, s in keys:
            if not s:
                continue
            tot[cat] += 1
            key = s.replace(" ", "")[:30]
            if key and key in blob:
                hit[cat] += 1
        rate = {c: f"{hit[c]}/{tot[c]}" for c in tot}
        print(f"\n{prof}（解码 {got/1e6:.1f}M token）")
        print("  " + " · ".join(f"{c}:{v}" for c, v in rate.items()))


if __name__ == "__main__":
    main()
