# -*- coding: utf-8 -*-
"""Shuffle kept_part JSONL docs (document order randomized) so that token-cap truncation is unbiased."""
import glob, gzip, os, random, sys, time

S1 = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/edu_s1"
t0 = time.time()
files = sorted(glob.glob(S1 + "/kept_part-*.jsonl.gz"))
lines = []
for f in files:
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        lines.extend(fh.readlines())
print("loaded", len(lines), "lines", round(time.time() - t0, 1), flush=True)
rng = random.Random(20261221)
rng.shuffle(lines)
OUT = S1 + "/shuf"
os.makedirs(OUT, exist_ok=True)
PART = 100_000
n = 0
for i in range(0, len(lines), PART):
    part = lines[i:i + PART]
    with gzip.open(os.path.join(OUT, "shuf_part-%03d.jsonl.gz" % n), "wt", encoding="utf-8", compresslevel=1) as fh:
        fh.writelines(part)
    n += 1
    print("wrote", n, len(part), round(time.time() - t0, 1), flush=True)
print("DONE", n, "parts")
