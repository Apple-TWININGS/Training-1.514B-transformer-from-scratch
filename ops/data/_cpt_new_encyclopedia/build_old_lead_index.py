# -*- coding: utf-8 -*-
"""Build lead-fingerprint index from old used raw zhwiki_clean (36 shards).
fingerprint = blake2b-128(first 64 CJK/alnum chars of article lead).
Only first 300 tokens of each doc are decoded (enough for 64 alnum chars)."""
import glob, hashlib, json, os, re, sys, time
from multiprocessing import get_context
import numpy as np
from tokenizers import Tokenizer

BUILD = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build"
OUT = BUILD + "/old_wiki_lead.npy"
FILES = sorted(glob.glob("/root/autodl-tmp/zhwiki_clean/*.bin"))
K = 64
NORM_RE = re.compile(r"[^0-9A-Za-z\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_tok = None


def init():
    global _tok
    _tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")


def work(f):
    a = np.memmap(f, dtype="<u2", mode="r")
    eos = np.flatnonzero(a == 1)
    out = []
    n = 0
    for en in eos.tolist():
        st = n
        n = en + 1
        if en <= st:
            continue
        seq = a[st:min(en, st + 300)].astype(np.int64)
        try:
            t = _tok.decode(seq.tolist(), skip_special_tokens=False)
        except Exception:
            t = ""
        s = NORM_RE.sub("", t)[:K]
        out.append(hashlib.blake2b(s.encode("utf-8"), digest_size=16).digest())
    return len(eos), out


def main():
    t0 = time.time()
    ctx = get_context("fork")
    allh = []
    docs = 0
    with ctx.Pool(processes=min(36, len(FILES)), initializer=init) as pool:
        for i, (nd, hs) in enumerate(pool.imap_unordered(work, FILES)):
            allh.extend(hs)
            docs += nd
            if (i + 1) % 6 == 0:
                print(f"  shards {i+1}/{len(FILES)} docs={docs} elapsed={time.time()-t0:.0f}s", flush=True)
    arr = np.array(allh, dtype="V16")
    arr = np.sort(arr)
    np.save(OUT, arr)
    json.dump({"source": "/root/autodl-tmp/zhwiki_clean/*.bin", "docs": docs, "k": K,
               "entries": int(arr.size), "unique": int(np.unique(arr).size),
               "note": "blake2b-128(first 64 CJK/alnum chars of decoded lead, only first 300 tokens decoded)",
               "elapsed_s": round(time.time() - t0, 1)},
              open(BUILD + "/old_wiki_lead_meta.json", "w"), ensure_ascii=False, indent=1)
    print("DONE docs", docs, "entries", arr.size, "elapsed", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
