# -*- coding: utf-8 -*-
"""en_edu（FineWeb-Edu 10BT）去重与质量检查（2026-11-13）

背景：这批英文语料是按 our 65k 词表 tokenize 成 uint16 bin 的（10.53B token / 8 片）。
parquet 原件已删，所以从 bin 抽样解码做质检。

做四件事：
  ① 文档级统计：长度分布、语言构成、符号噪声
  ② 重复度：unique-3gram 比 + zlib 压缩比（越接近 1 越重复）
  ③ **近重复检测**：MinHash(8-gram, 64 perm) + LSH 分桶，估计 dup 比例
  ④ 与中文桶（mnbvc_clean）同样本量对照，给出"要不要过滤/过滤多少"的建议
"""
from __future__ import annotations

import collections
import glob
import io
import json
import os
import re
import zlib

import numpy as np

BINS = sorted(glob.glob("/root/autodl-tmp/corpus-v21/en_edu/*.bin"))
REF = sorted(glob.glob("/root/autodl-tmp/corpus-v21/mnbvc_clean/*.bin"))

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
READ_TOK = 40_000_000        #: 每片读多少 token 用于抽样
MAX_DOCS = 6_000             #: 每片最多取多少文档
MIN_DOC_TOK = 20
CJK = re.compile(r"[\u4e00-\u9fff]")
ALPHA = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"\d")
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def load_docs(paths, read_tok, max_docs, tok):
    docs = []
    for p in paths:
        d = np.memmap(p, dtype=np.uint16, mode="r")
        n = min(len(d), read_tok)
        text = tok.decode(np.asarray(d[:n]).tolist())
        parts = text.split("\x00") if "\x00" in text else None
        #: EOS 在 decode 后通常不可见，可靠性靠 token 切分
        ids = np.asarray(d[:n])
        pos = np.flatnonzero(ids == EOS)
        start = 0
        for end in pos[: max_docs * 2]:
            seg = ids[start:end]
            start = end + 1
            if len(seg) < MIN_DOC_TOK:
                continue
            docs.append(tok.decode(seg.tolist()))
            if len(docs) >= max_docs:
                break
        if len(docs) >= max_docs:
            break
    return docs


def doc_stats(docs):
    lens = [len(d) for d in docs]
    cjk = sum(len(CJK.findall(d)) for d in docs)
    alpha = sum(len(ALPHA.findall(d)) for d in docs)
    digit = sum(len(DIGIT.findall(d)) for d in docs)
    punct = sum(len(PUNCT.findall(d)) for d in docs)
    total = max(1, sum(lens))
    return {
        "docs": len(docs),
        "chars": total,
        "len_p10": int(np.percentile(lens, 10)),
        "len_p50": int(np.percentile(lens, 50)),
        "len_p90": int(np.percentile(lens, 90)),
        "cjk_ratio": cjk / total,
        "alpha_ratio": alpha / total,
        "digit_ratio": digit / total,
        "punct_ratio": punct / total,
    }


def repetition_stats(docs):
    """unique-3gram 比 + 压缩比（都在去掉空白后算）。"""
    u3, tot3, comp, raw = 0, 0, 0, 0
    for d in docs[:2000]:
        s = re.sub(r"\s+", " ", d)[:4000]
        if len(s) < 60:
            continue
        words = s.split()
        tris = list(zip(words, words[1:], words[2:]))
        u3 += len(set(tris))
        tot3 += max(1, len(tris))
        comp += len(zlib.compress(s.encode("utf-8"), 6))
        raw += len(s.encode("utf-8"))
    return {"unique_3gram": u3 / max(1, tot3), "zlib_ratio": comp / max(1, raw)}


def minhash_shingles(text, k=5, cap=400):
    words = re.findall(r"\w+", text.lower())[:cap]
    grams = {" ".join(words[i:i + k]) for i in range(max(0, len(words) - k + 1))}
    return grams


def near_dup_rate(docs, perms=64, bands=8, threshold_report=True):
    """MinHash + LSH：返回估计的近重复比例。"""
    if not docs:
        return 0.0, 0
    rng = np.random.default_rng(0)
    a = rng.integers(1, 2**31 - 1, size=perms, dtype=np.int64)
    b = rng.integers(0, 2**31 - 1, size=perms, dtype=np.int64)
    P = 2147483647

    sigs = []
    for d in docs:
        grams = minhash_shingles(d)
        if not grams:
            sigs.append(None)
            continue
        h = np.array([zlib.crc32(g.encode()) & 0x7FFFFFFF for g in grams], dtype=np.int64)
        with np.errstate(over="ignore"):
            sig = ((a[None, :] * h[:, None] + b[None, :]) % P).min(axis=0)
        sigs.append(sig)

    rows = perms // bands
    buckets = collections.defaultdict(list)
    for i, s in enumerate(sigs):
        if s is None:
            continue
        for bi in range(bands):
            key = (bi, tuple(s[bi * rows:(bi + 1) * rows].tolist()))
            buckets[key].append(i)

    dup = set()
    for key, ids in buckets.items():
        if len(ids) > 1:
            for i in ids[1:]:
                dup.add(i)
    rate = len(dup) / max(1, len([s for s in sigs if s is not None]))
    return rate, len(dup)


def main():
    tok = None
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    out = {}

    print(f"en_edu 分片 {len(BINS)} 个", flush=True)
    docs = load_docs(BINS, READ_TOK, MAX_DOCS, tok)
    print(f"抽样文档 {len(docs):,}", flush=True)
    st = doc_stats(docs)
    st.update(repetition_stats(docs))
    rate, ndup = near_dup_rate(docs)
    st["near_dup_rate"] = rate
    st["near_dup_docs"] = ndup
    out["en_edu"] = st
    print("en_edu:", json.dumps(st, ensure_ascii=False), flush=True)

    if REF:
        ref = load_docs(REF[:3], READ_TOK // 2, MAX_DOCS // 2, tok)
        rst = doc_stats(ref)
        rst.update(repetition_stats(ref))
        rr, rn = near_dup_rate(ref)
        rst["near_dup_rate"] = rr
        rst["near_dup_docs"] = rn
        out["mnbvc_clean（对照）"] = rst
        print("mnbvc:", json.dumps(rst, ensure_ascii=False), flush=True)

    json.dump(out, io.open("/root/_qc_en_edu.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n写入 /root/_qc_en_edu.json")

    e = out["en_edu"]
    print("\n=== 判定 ===")
    print(f"  英文占比(alpha) {e['alpha_ratio']:.1%} · 重复度 unique-3gram {e['unique_3gram']:.2f}")
    print(f"  近重复 {e['near_dup_rate']:.1%} · 文档中位长度 {e['len_p50']:,} 字符")
    if e["near_dup_rate"] < 0.02 and e["unique_3gram"] > 0.85:
        print("  ✅ 干净，可直接进配比")
    elif e["near_dup_rate"] < 0.10:
        print("  🟡 有少量近重复，建议按 LSH 桶去重（成本低）")
    else:
        print("  ⚠️ 近重复偏高，进配比前必须去重")


if __name__ == "__main__":
    main()
