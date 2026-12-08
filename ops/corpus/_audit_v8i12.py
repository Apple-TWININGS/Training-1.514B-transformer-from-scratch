# -*- coding: utf-8 -*-
"""Audit v8i12 buckets: EOS health, intra-doc repetition, cross-bucket near-dup."""
import collections
import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path("/root/autodl-tmp/corpus-v2-full-v8i12")
MAX_TOK = 4_000_000
MAX_DOCS = 3000
SH, K, BANDS, JAC = 8, 64, 16, 0.80
PRIMES = np.array([2654435761, 40503, 2246822519, 3266489917, 374761393,
                   668265263, 1274126177, 2147483647], dtype=np.uint64)
PERMS = np.array([((j * 0x9E3779B97F4A7C15) & ((1 << 63) - 1)) for j in range(K)], dtype=np.uint64)

BUCKETS = ["new_encyclopedia", "new_math_zh", "new_reason_zh", "new_dialogue_zh", "new_story_zh",
           "new_law_zh", "new_oss_zh", "new_edu_zh", "new_zh_tech", "new_bio_zh", "new_api_know",
           "new_letter_zh", "new_rpg_rules", "new_fiction_zh", "replay_math", "replay_en",
           "replay_code", "new_foreign_math", "new_foreign_code"]


def load_docs(bucket):
    b = ROOT / bucket
    files = sorted(b.glob("*.bin"))
    docs = []
    got = 0
    for f in files:
        ids = np.fromfile(f, dtype=np.uint16)
        if ids.size == 0:
            continue
        eos = int((ids == 1).sum())
        start = 0
        for i, t in enumerate(ids):
            if t == 1:
                if i > start and len(docs) < MAX_DOCS:
                    docs.append(ids[start:i])
                start = i + 1
                if len(docs) >= MAX_DOCS:
                    break
        got += ids.size
        if got >= MAX_TOK or len(docs) >= MAX_DOCS:
            break
    return docs, got


def max_rep(ids, cap=3000):
    n = len(ids) - SH + 1
    if n <= 0:
        return 1
    idx = np.linspace(0, n - 1, min(n, cap)).astype(np.int64)
    w = np.lib.stride_tricks.sliding_window_view(ids, SH)[idx].astype(np.uint64)
    h = (w * PRIMES).sum(axis=1)
    h ^= h >> np.uint64(29)
    _, counts = np.unique(h, return_counts=True)
    return int(counts.max()) if len(counts) else 1


def sig(ids):
    n = len(ids) - SH + 1
    if n <= 0:
        return np.full(K, 2**63 - 1, dtype=np.uint64)
    idx = np.linspace(0, n - 1, min(n, 1200)).astype(np.int64)
    w = np.lib.stride_tricks.sliding_window_view(ids, SH)[idx].astype(np.uint64)
    h = (w * PRIMES).sum(axis=1)
    h ^= h >> np.uint64(29)
    return np.min(h[None, :] ^ PERMS[:, None], axis=1)


def bands_of(s):
    return [(bi, hashlib.sha1(s[bi * (K // BANDS):(bi + 1) * (K // BANDS)].tobytes()).hexdigest())
            for bi in range(BANDS)]


def main():
    stats = {}
    sigs = {}
    for b in BUCKETS:
        if not (ROOT / b).exists():
            stats[b] = {"error": "missing"}
            continue
        docs, tok = load_docs(b)
        if not docs:
            stats[b] = {"error": "no docs"}
            continue
        lens = [len(d) for d in docs]
        eoses = len(docs)
        maxrep = [max_rep(d) for d in docs]
        intra_bad = sum(1 for r in maxrep if r > 100)
        zeroish = sum(1 for d in docs if float((d == 0).mean()) > 0.2)
        sigs[b] = [sig(d) for d in docs[: MAX_DOCS]]
        stats[b] = {
            "docs": len(docs),
            "tokens_sampled": int(tok),
            "eos_per_1k": round(1000 * eoses / max(1, len(docs)), 1),
            "p50_len": int(np.median(lens)) if lens else 0,
            "intra_rep_gt100_pct": round(100 * intra_bad / len(docs), 1),
            "max_rep_median": int(np.median(maxrep)) if maxrep else 0,
            "zero_token_docs_pct": round(100 * zeroish / len(docs), 1),
        }
        print(b, json.dumps(stats[b]), flush=True)
    # cross-bucket near-dup for selected pairs
    pairs = [("new_encyclopedia", "new_api_know"), ("new_encyclopedia", "new_bio_zh"),
             ("new_math_zh", "replay_math"), ("new_math_zh", "new_foreign_math"),
             ("new_reason_zh", "replay_math"), ("new_law_zh", "new_oss_zh"),
             ("new_zh_tech", "new_encyclopedia"), ("new_fiction_zh", "new_story_zh"),
             ("new_fiction_zh", "new_rpg_rules"), ("new_edu_zh", "new_encyclopedia"),
             ("new_dialogue_zh", "new_story_zh"), ("new_foreign_code", "replay_code")]
    cross = {}
    for a, b in pairs:
        if a not in sigs or b not in sigs:
            continue
        bands = collections.defaultdict(list)
        for s in sigs[b]:
            for bi in range(BANDS):
                bands[(bi, hashlib.sha1(s[bi * (K // BANDS):(bi + 1) * (K // BANDS)].tobytes()).hexdigest())].append(s)
        hit = 0
        for s in sigs[a]:
            dup = False
            for bi in range(BANDS):
                h = hashlib.sha1(s[bi * (K // BANDS):(bi + 1) * (K // BANDS)].tobytes()).hexdigest()
                for prev in bands.get((bi, h), []):
                    if float(np.mean(s == prev)) >= JAC:
                        dup = True
                        break
                if dup:
                    break
            hit += int(dup)
        cross[f"{a}~{b}"] = round(100 * hit / max(1, len(sigs[a])), 1)
        print("CROSS", a, "~", b, cross[f"{a}~{b}"], "%", flush=True)
    pathlib.Path("/root/_audit_v8i12.json").write_text(
        json.dumps({"stats": stats, "cross_pct": cross}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
