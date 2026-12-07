# -*- coding: utf-8 -*-
"""v8i5b: extra dedup for new_behavior (OCR/copy + MinHash) and table_rag (MinHash + template filter)."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re

import numpy as np

EOS = 1
SH = 8
PRIMES = np.array([2654435761, 40503, 2246822519, 3266489917, 374761393,
                   668265263, 1274126177, 2147483647], dtype=np.uint64)
K, BANDS, JAC = 64, 16, 0.80


def read_ids(p):
    return np.fromfile(str(p), dtype=np.uint16)


def iter_docs(ids):
    s = 0
    for i, t in enumerate(ids):
        if t == EOS:
            if i > s:
                yield ids[s:i]
            s = i + 1


def shingles(ids, cap=1500):
    n = len(ids) - SH + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    idx = np.linspace(0, n - 1, min(n, cap)).astype(np.int64)
    w = np.lib.stride_tricks.sliding_window_view(ids, SH)[idx].astype(np.uint64)
    h = (w * PRIMES).sum(axis=1)
    h ^= h >> np.uint64(29)
    return h


PERMS = np.array([((j * 0x9E3779B97F4A7C15) & ((1 << 63) - 1)) for j in range(K)], dtype=np.uint64)

def sig_of(hs):
    if hs.size == 0:
        return np.full(K, 2**63 - 1, dtype=np.uint64)
    return np.min(hs[None, :] ^ PERMS[:, None], axis=1)


def uniq_ratio(txt):
    t = re.sub(r"\s+", "", txt or "")
    if len(t) < 64:
        return 0.0
    grams = [t[i:i + 8] for i in range(0, len(t) - 7)]
    return len(set(grams)) / max(1, len(grams))


def write_docs(path, docs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for d in docs:
            np.asarray(d, dtype=np.uint16).tofile(f)
            np.array([EOS], dtype=np.uint16).tofile(f)


def dedupe_bucket(src, out, name, tok, behavior=False, template=False, max_docs=10**9):
    files = sorted(pathlib.Path(src).glob("*.bin"))
    kept, stats = [], {"files": len(files), "docs": 0, "kept": 0,
                       "drop_ocr": 0, "drop_copy": 0, "drop_dup": 0, "drop_template": 0}
    bands = collections.defaultdict(list)
    ocr_marks = ("\uf0a3", "□", "\ufffd")
    for f in files:
        for d in iter_docs(read_ids(f)):
            if stats["docs"] >= max_docs:
                break
            stats["docs"] += 1
            txt = tok.decode(d.tolist()) if tok else ""
            if behavior:
                if any(m in txt for m in ocr_marks) or txt.count("|") > 40:
                    stats["drop_ocr"] += 1
                    continue
                m = re.search(r"答[:：]\s*(.+)$", txt, re.S)
                sm = re.search(r"(?:资料|材料)[:：]\s*(.+?)(?:问题[:：]|$)", txt, re.S)
                if m and sm:
                    ans = re.sub(r"\s+", "", m.group(1))[:400]
                    src_t = re.sub(r"\s+", "", sm.group(1))[:2000]
                    if ans and len(ans) >= 40:
                        grams = {ans[i:i + 6] for i in range(0, len(ans) - 5, 3)}
                        if sum(1 for g in grams if g in src_t) / max(1, len(grams)) > 0.6:
                            stats["drop_copy"] += 1
                            continue
            if template and uniq_ratio(txt) < 0.05 and len(re.sub(r"\s+", "", txt)) > 80:
                stats["drop_template"] += 1
                continue
            sig = sig_of(shingles(d))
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
                stats["drop_dup"] += 1
                continue
            for bi in range(BANDS):
                h = hashlib.sha1(sig[bi * (K // BANDS):(bi + 1) * (K // BANDS)].tobytes()).hexdigest()
                bands[(bi, h)].append(sig)
            kept.append(d)
            stats["kept"] += 1
    write_docs(pathlib.Path(out) / name / f"{name}_clean-000.bin", kept)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--buckets", default="new_behavior,table_rag")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    a = ap.parse_args()
    tok = None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tok)
    except Exception as e:
        print("no tokenizer", e, flush=True)
    stats = {}
    buckets = [b.strip() for b in a.buckets.split(",") if b.strip()]
    if "new_behavior" in buckets:
        stats["new_behavior"] = dedupe_bucket(pathlib.Path(a.corp) / "new_behavior", a.out,
                                              "new_behavior", tok, behavior=True)
        print("new_behavior", json.dumps(stats["new_behavior"], ensure_ascii=False), flush=True)
    if "table_rag" in buckets:
        stats["table_rag"] = dedupe_bucket(pathlib.Path(a.corp) / "table_rag", a.out,
                                           "table_rag", tok, template=True)
        print("table_rag", json.dumps(stats["table_rag"], ensure_ascii=False), flush=True)
    pathlib.Path(a.out, "clean_stats_v8i5b.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
