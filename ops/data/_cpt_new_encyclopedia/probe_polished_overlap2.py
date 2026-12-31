# -*- coding: utf-8 -*-
"""Try stronger space normalization to align polished body tokens with old raw token streams."""
import glob, gzip, hashlib, json, re, sys
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
from wiki_clean_v2 import polish_text

IDX = "/root/autodl-tmp/corpus-knowledge-cpt/_cwt_build/old_index"
Uf = np.load(IDX + "/union.full.npy", mmap_mode="r")
Up = np.load(IDX + "/union.p128.npy", mmap_mode="r")
tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
SP = " \t\u00a0\u3000"
CJKCH = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
PUNCH = "，。；：！？、）】》」』”（【《「『“"
RE1 = re.compile("[" + SP + "]+(?=[" + CJKCH + PUNCH + "])")
RE2 = re.compile("(?<=[" + CJKCH + PUNCH + "])[" + SP + "]+")


def polish2(t):
    t = polish_text(t)
    t = RE2.sub("", t)
    t = RE1.sub("", t)
    return t


def in_sorted(arr, x):
    pos = np.searchsorted(arr, x); pos = np.clip(pos, 0, len(arr) - 1)
    return arr[pos] == x


files = sorted(glob.glob("/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/wiki_s1/kept_part-*.jsonl.gz"))
recs = []
for f in files:
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        for i, ln in enumerate(fh):
            if i % 401 == 0:
                recs.append(json.loads(ln))
for label, fn in (("polish2", polish2),):
    texts = [fn(r["pre"]) for r in recs]
    encs = tok.encode_batch(texts, add_special_tokens=False)
    FH = []; PH = []
    for e in encs:
        b = np.asarray(e.ids, dtype="<u2").tobytes()
        FH.append(hashlib.blake2b(b, digest_size=16).digest())
        PH.append(hashlib.blake2b(b[:256], digest_size=16).digest())
    FH = np.array(FH, dtype="V16"); PH = np.array(PH, dtype="V16")
    print(label, "full hits", int(in_sorted(Uf, FH).sum()), "p128 hits", int(in_sorted(Up, PH).sum()), "/", len(FH))
    miss = np.flatnonzero(~in_sorted(Up, PH))[:5]
    for i in miss:
        print("  MISS", recs[i]["title"], "|", repr(texts[i][:160]))
    hit = np.flatnonzero(in_sorted(Up, PH))[:3]
    for i in hit:
        print("  HIT", recs[i]["title"], "|", repr(texts[i][:160]))
