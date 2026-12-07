# -*- coding: utf-8 -*-
"""v8i5 corpus cleaning: intra-doc n-gram dedup + cross-doc MinHash + behavior/OCR filtering.

Buckets handled:
  - project_code, agent_traj: intra-doc 8-gram repetition trim + cross-doc MinHash near-dup drop
  - new_behavior: drop OCR table garbage (\\uf0a3 etc.) and "answer copies source" samples
  - instr: report language mix only (weight handled in trainer mix, not data)

Usage (on 002, read-only on v8i4; writes to a new dir):
  python ops/corpus/_clean_v8i5.py --v8i4 /root/autodl-tmp/corpus-v2-full-v8i4 \
      --out /root/autodl-tmp/corpus-v2-full-v8i5 --buckets project_code,agent_traj,new_behavior
  python ops/corpus/_clean_v8i5.py --v8i4 ... --out ... --buckets instr --report-only
"""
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
SHINGLE = 8
MAX_REP_DROP = 120          # intra-doc: drop doc if max 8-gram count exceeds this
MAX_LINE_DUP = 0.35         # intra-doc: drop doc if duplicate-line ratio > this
MINHASH_K = 64
MINHASH_BANDS = 16
JACCARD_DROP = 0.80


def read_ids(path: pathlib.Path, limit: int = 0) -> np.ndarray:
    try:
        return np.fromfile(str(path), dtype=np.uint16, count=limit or -1)
    except Exception:
        return np.zeros(0, dtype=np.uint16)


def iter_docs(ids: np.ndarray):
    start = 0
    for i, t in enumerate(ids):
        if t == EOS:
            if i > start:
                yield ids[start:i]
            start = i + 1


def max_rep8_nonws(text: str) -> int:
    """8-gram repetition on the whitespace-stripped text (avoids indentation false positives)."""
    t = re.sub(r"\s+", "", text or "")
    n = len(t)
    if n < SHINGLE:
        return 1
    c = collections.Counter(t[i:i + SHINGLE] for i in range(n - SHINGLE + 1))
    return max(c.values()) if c else 1


def minhash_sig(ids: np.ndarray, k: int = MINHASH_K) -> np.ndarray:
    n = len(ids)
    if n < SHINGLE:
        return np.full(k, 2**63 - 1, dtype=np.uint64)
    hs = np.array([hash(ids[i:i + SHINGLE].tobytes()) & ((1 << 63) - 1)
                   for i in range(0, n - SHINGLE + 1, max(1, (n - SHINGLE + 1) // 2000))],
                  dtype=np.uint64)
    if hs.size == 0:
        return np.full(k, 2**63 - 1, dtype=np.uint64)
    # k deterministic permutations via multiply-xor
    out = np.empty(k, dtype=np.uint64)
    for j in range(k):
        out[j] = int(np.min(hs ^ np.uint64((j * 0x9E3779B97F4A7C15) & ((1 << 63) - 1))))
    return out


def write_docs(path: pathlib.Path, docs: list[np.ndarray]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for d in docs:
            np.asarray(d, dtype=np.uint16).tofile(f)
            np.array([EOS], dtype=np.uint16).tofile(f)


def clean_code_like(src_dir: pathlib.Path, out_dir: pathlib.Path, name: str, tok=None):
    files = sorted(src_dir.glob("*.bin"))
    kept = []
    stats = {"src_files": len(files), "docs": 0, "kept": 0, "drop_intra_rep": 0,
             "drop_line_dup": 0, "drop_cross_dup": 0}
    seen_bands = collections.defaultdict(list)
    for f in files:
        ids = read_ids(f)
        for d in iter_docs(ids):
            stats["docs"] += 1
            ids64 = d.astype(np.int64)
            txt = tok.decode(d.tolist()) if tok is not None else ""
            rep = max_rep8_nonws(txt)
            if rep > MAX_REP_DROP:  # non-whitespace shingles only
                stats["drop_intra_rep"] += 1
                continue
            # exact duplicate-line trim (tokens: use newline token id if tokenizer available)
            if tok is not None and len(d) > 64:
                txt = tok.decode(d.tolist())
                lines = [l.strip() for l in txt.split("\n") if l.strip()]
                if lines:
                    dup = 1 - len(set(lines)) / len(lines)
                    if dup > MAX_LINE_DUP:
                        stats["drop_line_dup"] += 1
                        continue
            sig = minhash_sig(ids64)
            bands = [hashlib.sha1(sig[b * (MINHASH_K // MINHASH_BANDS):(b + 1) * (MINHASH_K // MINHASH_BANDS)].tobytes()).hexdigest()
                     for b in range(MINHASH_BANDS)]
            dup = False
            for b_i, h in enumerate(bands):
                for prev in seen_bands[(b_i, h)]:
                    if np.mean(sig == prev) >= JACCARD_DROP:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                stats["drop_cross_dup"] += 1
                continue
            for b_i, h in enumerate(bands):
                seen_bands[(b_i, h)].append(sig)
            kept.append(d)
            stats["kept"] += 1
    out = out_dir / name / f"{name}_clean-000.bin"
    write_docs(out, kept)
    return stats


def iter_text_docs(ids: np.ndarray, tok):
    for d in iter_docs(ids):
        yield d, tok.decode(d.tolist())


def clean_behavior(src_dir: pathlib.Path, out_dir: pathlib.Path, name: str, tok):
    files = sorted(src_dir.glob("*.bin"))
    kept, stats = [], {"src_files": len(files), "docs": 0, "kept": 0,
                       "drop_ocr": 0, "drop_copy": 0}
    ocr_marks = ("\uf0a3", "□", "\ufffd")
    for f in files:
        ids = read_ids(f)
        for d, txt in iter_text_docs(ids, tok):
            stats["docs"] += 1
            if any(m in txt for m in ocr_marks) or txt.count("|") > 40:
                stats["drop_ocr"] += 1
                continue
            # answer copies source: doc format has 资料/问题/答
            m = re.search(r"答[:：]\s*(.+)$", txt, re.S)
            src_m = re.search(r"(?:资料|材料)[:：]\s*(.+?)(?:问题[:：]|$)", txt, re.S)
            if m and src_m:
                ans = re.sub(r"\s+", "", m.group(1))[:400]
                src = re.sub(r"\s+", "", src_m.group(1))[:2000]
                if ans and len(ans) >= 40:
                    grams = {ans[i:i + 6] for i in range(0, len(ans) - 5, 3)}
                    cover = sum(1 for g in grams if g in src) / max(1, len(grams))
                    if cover > 0.6:
                        stats["drop_copy"] += 1
                        continue
            kept.append(d)
            stats["kept"] += 1
    out = out_dir / name / f"{name}_clean-000.bin"
    write_docs(out, kept)
    return stats


def report_instr(src_dir: pathlib.Path, tok):
    files = sorted(src_dir.glob("*.bin"))
    zh_chars, all_chars, n = 0, 0, 0
    for f in files[:3]:
        ids = read_ids(f)
        for d, txt in iter_text_docs(ids, tok):
            n += 1
            zh_chars += sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
            all_chars += len(txt)
            if n >= 200:
                break
        if n >= 200:
            break
    return {"docs_sampled": n, "zh_char_ratio": round(zh_chars / max(1, all_chars), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8i4", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--buckets", default="project_code,agent_traj,new_behavior")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    root = pathlib.Path(a.v8i4)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tok)
    except Exception as e:
        print("tokenizer unavailable:", e, flush=True)
    all_stats = {}
    for b in a.buckets.split(","):
        b = b.strip()
        if not b:
            continue
        d = root / b
        if not d.exists():
            all_stats[b] = {"error": "missing"}
            continue
        if b == "instr":
            all_stats[b] = report_instr(d, tok) if tok else {"error": "no tokenizer"}
            continue
        if a.report_only:
            continue
        if b in ("new_behavior",):
            st = clean_behavior(d, out, b, tok) if tok else {"error": "no tokenizer"}
        else:
            st = clean_code_like(d, out, b, tok)
        all_stats[b] = st
        print(b, json.dumps(st, ensure_ascii=False), flush=True)
    (out / "clean_stats.json").write_text(json.dumps(all_stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("WROTE", out / "clean_stats.json", flush=True)


if __name__ == "__main__":
    main()
