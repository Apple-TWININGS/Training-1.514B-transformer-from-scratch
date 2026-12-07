# -*- coding: utf-8 -*-
"""Fast per-bucket quality stats: cross-doc near-dup, intra-doc rep, EOS health, language ratio.

Usage: python ops/corpus/_bucket_stats.py --corp /root/autodl-tmp/corpus-v2-full-v8i4 \
  --buckets agent_traj,instr,new_encyclopedia --max-docs 8000 --out /root/_bucket_stats.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re

import numpy as np

EOS = 1
SH = 8
PRIMES = np.array([2654435761, 40503, 2246822519, 3266489917, 374761393,
                   668265263, 1274126177, 2147483647], dtype=np.uint64)
K, BANDS, JAC = 64, 16, 0.80


def read_ids(path):
    return np.fromfile(str(path), dtype=np.uint16)


def iter_docs(ids):
    start = 0
    for i, t in enumerate(ids):
        if t == EOS:
            if i > start:
                yield ids[start:i]
            start = i + 1


def rep8(ids, tok, max_win=6000):
    n = len(ids) - SH + 1
    if n <= 0:
        return 1
    win = np.lib.stride_tricks.sliding_window_view(ids, SH)[:max_win]
    vals = (win.astype(np.uint64) * PRIMES).sum(axis=1)
    vals ^= vals >> np.uint64(29)
    uniq, counts = np.unique(vals, return_counts=True)
    best = int(counts.max())
    if tok is not None and best > 30:
        # verify the top shingle is content (not all whitespace)
        idx = int(np.argmax(counts))
        sample = win[vals == uniq[idx]][0]
        if len(re.sub(r"\s+", "", tok.decode(sample.tolist()))) < 2:
            return 1
    return best


def minhash(hs, k=K):
    if hs.size == 0:
        return np.full(k, 2**63 - 1, dtype=np.uint64)
    out = np.empty(k, dtype=np.uint64)
    for j in range(k):
        out[j] = int(np.min(hs ^ np.uint64((j * 0x9E3779B97F4A7C15) & ((1 << 63) - 1))))
    return out


def shingle_hashes(ids, max_sh=1500):
    n = len(ids) - SH + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    idx = np.linspace(0, n - 1, min(n, max_sh)).astype(np.int64)
    win = np.lib.stride_tricks.sliding_window_view(ids, SH)[idx].astype(np.uint64)
    h = (win * PRIMES).sum(axis=1)
    h ^= h >> np.uint64(29)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corp", required=True)
    ap.add_argument("--buckets", required=True)
    ap.add_argument("--max-docs", type=int, default=8000)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    corp = pathlib.Path(a.corp)
    tok = None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tok)
    except Exception as e:
        print("no tokenizer", e, flush=True)
    out = {}
    for b in a.buckets.split(","):
        b = b.strip()
        d = corp / b
        files = sorted(d.glob("*.bin")) if d.is_dir() else []
        if not files:
            out[b] = {"error": "missing"}
            continue
        stats = {"files": len(files), "docs": 0, "tokens": 0, "intra_rep_docs": 0,
                 "near_dup_docs": 0, "zh_ratio": 0.0, "tok_per_doc": 0.0}
        hist = collections.Counter()
        bands = collections.defaultdict(list)
        zh = tot_chars = 0
        rnd = random.Random(7)
        for fi, f in enumerate(files):
            ids = read_ids(f)
            # EOS health
            eos = int((ids == EOS).sum())
            stats.setdefault("eos_per_1k", [])
            stats["eos_per_1k"].append(round(1000 * eos / max(1, len(ids)), 1))
            for doc in iter_docs(ids):
                if stats["docs"] >= a.max_docs:
                    break
                n = len(doc)
                if n < 8:
                    continue
                stats["docs"] += 1
                stats["tokens"] += n
                hist[min(n // 64, 30)] += 1
                r = rep8(doc, tok)
                if r > 120:
                    stats["intra_rep_docs"] += 1
                hs = shingle_hashes(doc)
                sig = minhash(hs)
                dup = False
                for bi in range(BANDS):
                    h = hashlib.sha1(sig[bi * (K // BANDS):(bi + 1) * (K // BANDS)].tobytes()).hexdigest()
                    for prev in bands[(bi, h)]:
                        if np.mean(sig == prev) >= JAC:
                            dup = True
                            break
                    if dup:
                        break
                if dup:
                    stats["near_dup_docs"] += 1
                else:
                    for bi in range(BANDS):
                        h = hashlib.sha1(sig[bi * (K // BANDS):(bi + 1) * (K // BANDS)].tobytes()).hexdigest()
                        bands[(bi, h)].append(sig)
                if tok is not None and stats["docs"] % 10 == 0:
                    t = tok.decode(doc.tolist())
                    zh += sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
                    tot_chars += len(t)
            if stats["docs"] >= a.max_docs:
                break
        n = max(1, stats["docs"])
        stats["intra_pct"] = round(100 * stats["intra_rep_docs"] / n, 1)
        stats["near_dup_pct"] = round(100 * stats["near_dup_docs"] / n, 1)
        stats["zh_ratio"] = round(zh / max(1, tot_chars), 2)
        stats["tok_per_doc"] = round(stats["tokens"] / n)
        stats["len_p50_bucket"] = hist.most_common(3)
        out[b] = stats
        print(b, json.dumps({k: stats[k] for k in ("docs", "tokens", "intra_pct", "near_dup_pct", "zh_ratio", "tok_per_doc", "eos_per_1k")}, ensure_ascii=False), flush=True)
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
