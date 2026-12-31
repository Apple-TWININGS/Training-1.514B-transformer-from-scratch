# -*- coding: utf-8 -*-
"""Check whether old raw zhwiki_clean contains very recent (2026) content."""
import glob, numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")

phrases = ["2026国际篮联名人堂", "2026年国际足联世界杯", "2025年12月21日", "2026年12月"]
needles = {p: tok.encode(p).ids for p in phrases}
for p, ids in needles.items():
    print(p, len(ids), ids[:20])

fs = sorted(glob.glob("/root/autodl-tmp/zhwiki_clean/*.bin"))
hits = {p: 0 for p in phrases}
for f in fs[:6] + fs[-2:]:
    a = np.memmap(f, dtype=np.uint16, mode="r")
    b = a.tobytes()
    for p, ids in needles.items():
        nb = np.asarray(ids, dtype=np.uint16).tobytes()
        c = b.count(nb)
        hits[p] += c
        if c:
            print(f"  HIT {p} x{c} in {f.split('/')[-1]}")
print("hits:", hits)

# also count doc-level mentions of 2026
allhits = 0
for f in fs[:6]:
    a = np.fromfile(f, dtype=np.uint16)
    # token for "2026": find via encode
    ids2026 = tok.encode("2026").ids
    print("ids(2026)=", ids2026)
    idx = np.flatnonzero(a == 1)
    n = 0
    for s, e in zip(np.concatenate(([0], idx[:-1] + 1)), idx):
        seq = a[s:e]
        # search subsequence
        if len(seq) >= len(ids2026):
            # use bytes find
            if np.asarray(ids2026, dtype=np.uint16).tobytes() in seq.tobytes():
                n += 1
    print(f, "docs containing '2026':", n, "/", len(idx))
    allhits += n
print("total docs with 2026 in first 6 shards:", allhits)
