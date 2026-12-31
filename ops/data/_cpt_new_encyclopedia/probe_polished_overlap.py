# -*- coding: utf-8 -*-
"""Check whether polished body tokens (no title) align with old-used token hashes."""
import glob, gzip, hashlib, json, random, sys
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build")
from wiki_clean_v2 import polish_text

IDX = "/root/autodl-tmp/corpus-knowledge-cpt/_cwt_build/old_index"
Uf = np.load(IDX + "/union.full.npy", mmap_mode="r")
Up = np.load(IDX + "/union.p128.npy", mmap_mode="r")
tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")


def in_sorted(arr, x):
    pos = np.searchsorted(arr, x); pos = np.clip(pos, 0, len(arr) - 1)
    return arr[pos] == x


rng = random.Random(1)
files = sorted(glob.glob("/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/wiki_s1/kept_part-*.jsonl.gz"))
recs = []
for f in files:
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        part = []
        for i, ln in enumerate(fh):
            if i % 401 == 0:
                part.append(json.loads(ln))
        recs.extend(part)
print("sample", len(recs))
texts = [polish_text(r["pre"]) for r in recs]
encs = tok.encode_batch(texts, add_special_tokens=False)
FH = []; PH = []
for e in encs:
    b = np.asarray(e.ids, dtype="<u2").tobytes()
    FH.append(hashlib.blake2b(b, digest_size=16).digest())
    PH.append(hashlib.blake2b(b[:256], digest_size=16).digest())
FH = np.array(FH, dtype="V16"); PH = np.array(PH, dtype="V16")
print("polished-token vs old index: full hits", int(in_sorted(Uf, FH).sum()), "p128 hits", int(in_sorted(Up, PH).sum()), "/", len(FH))
# title-included prefix check too
encs2 = tok.encode_batch([r["title"] + "\n" + t for r, t in zip(recs, texts)], add_special_tokens=False)
PH2 = []
for e in encs2:
    b = np.asarray(e.ids, dtype="<u2").tobytes()
    PH2.append(hashlib.blake2b(b[:256], digest_size=16).digest())
print("title-included p128 hits", int(in_sorted(Up, np.array(PH2, dtype="V16")).sum()))
# first 128 tokens of body; print a couple hits
hitidx = np.flatnonzero(in_sorted(Up, PH))[:3]
for i in hitidx:
    print("HIT", recs[i]["title"], "|", texts[i][:200])
# miss examples
miss = np.flatnonzero(~in_sorted(Up, PH))[:4]
for i in miss:
    print("MISS", recs[i]["title"], "|", repr(texts[i][:200]))
