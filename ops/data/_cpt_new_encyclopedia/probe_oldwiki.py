# -*- coding: utf-8 -*-
"""Probe old wiki / edu bins: shapes, sample docs, dates."""
import os, glob, json, random
import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
tok = Tokenizer.from_file(TOK)
random.seed(7)


def doc_index(path, chunk=50_000_000):
    eos = []
    base = 0
    for i in range(0, os.path.getsize(path), chunk * 2):
        a = np.memmap(path, dtype=np.uint16, mode="r", offset=i, shape=(min(chunk, (os.path.getsize(path) - i) // 2),))
        idx = np.flatnonzero(a == 1).astype(np.int64) + base
        eos.append(idx)
        base += len(a)
    eos = np.concatenate(eos)
    starts = np.concatenate(([0], eos[:-1] + 1))
    return starts, eos


def show_docs(path, n=4, max_tok=700, seed=7):
    rng = random.Random(seed)
    starts, eos = doc_index(path)
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    print(f"\n=== {path}: tokens={len(arr)} docs={len(eos)} tail_eos={int(arr[-1]) if len(arr) else None}")
    picks = rng.sample(range(len(starts)), min(n, len(starts)))
    for j in picks:
        seq = arr[starts[j]:eos[j]].astype(np.int64).tolist()
        t = tok.decode(seq[:max_tok], skip_special_tokens=False)
        print(f"--- doc {j} off={starts[j]} ntok={len(seq)} | {t[:900]!r}")
    # year mentions over random 300 docs
    yrs = {}
    for j in rng.sample(range(len(starts)), min(300, len(starts))):
        seq = arr[starts[j]:eos[j]].astype(np.int64).tolist()
        t = tok.decode(seq, skip_special_tokens=False)
        for y in ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026"):
            if y in t:
                yrs[y] = yrs.get(y, 0) + 1
    print("year doc-hits/300:", yrs)


if __name__ == "__main__":
    targets = [
        "/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/new_encyclopedia_wiki2/clean__part-000.bin",
        "/root/autodl-tmp/corpus-knowledge-cpt/cpt800m_round2/wiki/clean__part-000.bin",
        "/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/new_edu_zh/edu_zh-000.bin",
        "/root/autodl-tmp/zhwiki_clean/zhwiki_p0_0001.bin",
    ]
    for p in targets:
        rp = os.path.realpath(p)
        if os.path.exists(rp):
            print("realpath", rp, os.path.getsize(rp))
            show_docs(rp, n=4, max_tok=600)
        else:
            print("MISSING", p)
    # list some dirs
    for d in ["/root/autodl-tmp/zhwiki_clean", "/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/new_encyclopedia", "/root/autodl-tmp/hf_extra/bins"]:
        if os.path.isdir(d):
            fs = sorted(os.listdir(d))
            print("\nDIR", d, len(fs), fs[:6], fs[-3:])
            for f in fs[:3]:
                print("  ", f, os.path.getsize(os.path.join(d, f)))
