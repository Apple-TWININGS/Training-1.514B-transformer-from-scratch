# -*- coding: utf-8 -*-
"""Fast v8i5 cleaner: numpy token-shingle intra-doc rep + cross-doc MinHash (no per-doc decode)."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import sys

import numpy as np

EOS = 1
SH = 8
MAX_REP_DROP = 120
MAX_LINE_DUP = 0.35
K = 64
BANDS = 16
JAC = 0.80
PRIMES = np.array([2654435761, 40503, 2246822519, 3266489917, 374761393,
                   668265263, 1274126177, 2147483647], dtype=np.uint64)


def read_ids(path):
    return np.fromfile(str(path), dtype=np.uint16)


def iter_docs(ids):
    start = 0
    for i, t in enumerate(ids):
        if t == EOS:
            if i > start:
                yield ids[start:i]
            start = i + 1


def shingle_hashes(ids, max_sh=2000):
    n = len(ids) - SH + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    if n > max_sh:
        idx = np.linspace(0, n - 1, max_sh).astype(np.int64)
    else:
        idx = np.arange(n)
    win = np.lib.stride_tricks.sliding_window_view(ids, SH)[idx].astype(np.uint64)
    h = (win * PRIMES).sum(axis=1)
    h ^= h >> np.uint64(29)
    return h


def intra_rep(ids, tok, max_sh=4000):
    """Max shingle repeat count on token level; ignore pure whitespace/punct shingles."""
    n = len(ids) - SH + 1
    if n <= 0:
        return 1
    win = np.lib.stride_tricks.sliding_window_view(ids, SH)[:max_sh]
    todo = win
    while len(todo):
        vals = (todo.astype(np.uint64) * PRIMES).sum(axis=1)
        vals ^= vals >> np.uint64(29)
        uniq, counts = np.unique(vals, return_counts=True)
        order = np.argsort(-counts)[:3]
        best = int(counts[order[0]]) if len(order) else 1
        # verify top shingles are content, otherwise pick next
        for oi in order:
            mask = vals == uniq[oi]
            sample = todo[np.argmax(mask)]
            if tok is not None:
                txt = re.sub(r"\s+", "", tok.decode(sample.tolist()))
                if len(txt) < 2:
                    continue
            return int(counts[oi])
        return best
    return 1


def minhash(hs, k=K):
    if hs.size == 0:
        return np.full(k, 2**63 - 1, dtype=np.uint64)
    out = np.empty(k, dtype=np.uint64)
    for j in range(k):
        out[j] = int(np.min(hs ^ np.uint64((j * 0x9E3779B97F4A7C15) & ((1 << 63) - 1))))
    return out


def write_docs(path, docs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for d in docs:
            np.asarray(d, dtype=np.uint16).tofile(f)
            np.array([EOS], dtype=np.uint16).tofile(f)


def clean_code(src, out, name, tok):
    files = sorted(pathlib.Path(src).glob("*.bin"))
    kept, stats = [], {"files": len(files), "docs": 0, "kept": 0, "drop_intra": 0, "drop_cross": 0}
    bands = collections.defaultdict(list)
    for fi, f in enumerate(files, 1):
        ids = read_ids(f)
        local = []
        for d in iter_docs(ids):
            stats["docs"] += 1
            rep = intra_rep(d, tok)
            if rep > MAX_REP_DROP:
                stats["drop_intra"] += 1
                continue
            hs = shingle_hashes(d)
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
                stats["drop_cross"] += 1
                continue
            for bi in range(BANDS):
                h = hashlib.sha1(sig[bi * (K // BANDS):(bi + 1) * (K // BANDS)].tobytes()).hexdigest()
                bands[(bi, h)].append(sig)
            kept.append(d)
            stats["kept"] += 1
        print(f"{name} file {fi}/{len(files)} docs {stats['docs']} kept {stats['kept']} "
              f"intra {stats['drop_intra']} cross {stats['drop_cross']}", flush=True)
    write_docs(pathlib.Path(out) / name / f"{name}_clean-000.bin", kept)
    return stats


def clean_behavior(src, out, name, tok):
    files = sorted(pathlib.Path(src).glob("*.bin"))
    kept, stats = [], {"files": len(files), "docs": 0, "kept": 0, "drop_ocr": 0, "drop_copy": 0}
    ocr_marks = ("\uf0a3", "□", "\ufffd")
    for f in files:
        for d in iter_docs(read_ids(f)):
            stats["docs"] += 1
            txt = tok.decode(d.tolist()) if tok else ""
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
            kept.append(d)
            stats["kept"] += 1
        print(f"{name} docs {stats['docs']} kept {stats['kept']} ocr {stats['drop_ocr']} copy {stats['drop_copy']}", flush=True)
    write_docs(pathlib.Path(out) / name / f"{name}_clean-000.bin", kept)
    return stats


def instr_report(src, tok):
    files = sorted(pathlib.Path(src).glob("*.bin"))
    zh = tot = n = 0
    for f in files[:2]:
        for d in iter_docs(read_ids(f)):
            txt = tok.decode(d.tolist())
            n += 1
            zh += sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
            tot += len(txt)
            if n >= 150:
                break
        if n >= 150:
            break
    return {"docs": n, "zh_ratio": round(zh / max(1, tot), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8i4", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--buckets", default="project_code,agent_traj,new_behavior")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    a = ap.parse_args()
    root = pathlib.Path(a.v8i4)
    out = pathlib.Path(a.out)
    tok = None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tok)
    except Exception as e:
        print("no tokenizer", e, flush=True)
    stats = {}
    for b in a.buckets.split(","):
        b = b.strip()
        d = root / b
        if not d.exists():
            stats[b] = {"error": "missing"}
            continue
        if b == "instr":
            stats[b] = instr_report(d, tok)
        elif b == "new_behavior":
            stats[b] = clean_behavior(d, out, b, tok)
        else:
            stats[b] = clean_code(d, out, b, tok)
        print(b, json.dumps(stats[b], ensure_ascii=False), flush=True)
    (out / "clean_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
