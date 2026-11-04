#!/usr/bin/env bash
set -u
/root/miniconda3/bin/python - <<'PY'
import json, os, glob, random, re, sys
import numpy as np
from tokenizers import Tokenizer

CORPORA = {
    "law":   {"dir": "/root/autodl-tmp/corpus-v21/law_zh",   "zh": True},
    "ind":   {"dir": "/root/autodl-tmp/corpus-v21/ind",      "zh": False},
    "books": {"dir": "/root/autodl-tmp/corpus-v21/books_zh",  "zh": True},
}
SEED_STATS = 20261101
SEED_POOL = 7
N_SAMPLE = 200
N_POOL = 1200

tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")

def load_segments(paths):
    """返回 (docs, meta)：docs 为 (file, start, end)。零字节分片跳过。"""
    docs, meta = [], []
    for p in sorted(paths):
        sz = os.path.getsize(p)
        if sz == 0:
            meta.append({"file": os.path.basename(p), "bytes": 0, "tokens": 0, "empty": True})
            continue
        a = np.memmap(p, dtype=np.uint16, mode="r")
        eos = np.flatnonzero(a == 1)
        starts = np.r_[0, eos + 1]
        ends = np.r_[eos, len(a)]
        n_before = len(docs)
        for s, e in zip(starts.tolist(), ends.tolist()):
            if e > s:
                docs.append((os.path.basename(p), int(s), int(e)))
        meta.append({"file": os.path.basename(p), "bytes": sz, "tokens": int(len(a)),
                     "eos": int(len(eos)), "segments": len(docs) - n_before})
        del a, eos, starts, ends
    return docs, meta

_ARR = {}
def get_arr(fname):
    if fname not in _ARR:
        _ARR[fname] = np.memmap(os.path.join(CUR_DIR, fname), dtype=np.uint16, mode="r")
    return _ARR[fname]

# 字符类别
def masks(codes, zh):
    ascii_ = codes < 128
    cjk = ((codes >= 0x4E00) & (codes <= 0x9FFF)) | ((codes >= 0x3400) & (codes <= 0x4DBF)) | \
          ((codes >= 0xF900) & (codes <= 0xFAFF)) | ((codes >= 0x20000) & (codes <= 0x2FA1F))
    if zh:
        allowed = ascii_ | cjk | ((codes >= 0x3000) & (codes <= 0x303F)) | \
                  ((codes >= 0xFF00) & (codes <= 0xFFEF)) | ((codes >= 0x2000) & (codes <= 0x206F)) | \
                  ((codes >= 0x2460) & (codes <= 0x24FF)) | ((codes >= 0x25A0) & (codes <= 0x25FF)) | \
                  (codes == 0x00A0) | (codes == 0x00B7) | (codes == 0xFEFF)
    else:
        allowed = ascii_ | ((codes >= 0x00C0) & (codes <= 0x024F)) | ((codes >= 0x1E00) & (codes <= 0x1EFF)) | \
                  ((codes >= 0x0300) & (codes <= 0x036F)) | ((codes >= 0x2000) & (codes <= 0x206F)) | \
                  (codes == 0x00A0) | (codes == 0x00B7)
    return cjk, allowed, ~allowed

def analyze(fname, s, e, zh):
    a = get_arr(fname)
    ids = a[s:e]
    n = int(len(ids))
    if n >= 4:
        u = ids.astype(np.uint64)
        grams = (u[:-3] << 48) | (u[1:-2] << 32) | (u[2:-1] << 16) | u[3:]
        nu = int(np.unique(grams).size)
        rep4 = 1.0 - nu / max(1, len(grams))
    else:
        rep4 = 0.0
    text = tok.decode(ids.tolist())
    if text:
        codes = np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype="<u4")
    else:
        codes = np.zeros(0, dtype="<u4")
    cjk, allowed, bad = masks(codes, zh)
    nch = int(len(codes))
    badcnt = int(bad.sum())
    ufffd = int((codes == 0xFFFD).sum())
    ctrl = int((bad & (codes < 32)).sum())
    head = re.sub(r"\s+", " ", text.strip())[:80]
    return {
        "len": n, "chars": nch, "rep4": round(rep4, 4),
        "bad_ratio": round(badcnt / nch, 6) if nch else 0.0,
        "cjk_chars": int(cjk.sum()), "ufffd": ufffd, "ctrl": ctrl,
        "moji": sum(text.count(m) for m in ("\u00c3", "\u00c2", "\u00e2\u20ac", "\u00ef\u00bf\u00bd")),
        "head": head,
        "bad_codes": np.unique(codes[bad]).tolist()[:8] if badcnt else [],
    }

out = {}
for key, cfg in CORPORA.items():
    CUR_DIR = cfg["dir"]
    _ARR.clear()
    paths = sorted(glob.glob(os.path.join(CUR_DIR, "*.bin")))
    docs, meta = load_segments(paths)
    n = len(docs)
    rng = random.Random(SEED_STATS)
    sample_idx = sorted(rng.sample(range(n), min(N_SAMPLE, n)))
    rng2 = random.Random(SEED_POOL)
    pool_idx = sorted(set(sample_idx) | set(rng2.sample(range(n), min(N_POOL, n))))
    res = {}
    for i in pool_idx:
        f, s, e = docs[i]
        res[i] = analyze(f, s, e, cfg["zh"])

    smp = [res[i] for i in sample_idx]
    lens = np.array([r["len"] for r in smp])
    chs = np.array([r["chars"] for r in smp])
    rep = np.array([r["rep4"] for r in smp])
    bad = np.array([r["bad_ratio"] for r in smp])
    total_chars = int(chs.sum())
    total_cjk = int(sum(r["cjk_chars"] for r in smp))
    total_bad = int(round(sum(r["bad_ratio"] * r["chars"] for r in smp)))
    exact4096 = sum(1 for d in docs if d[2] - d[1] == 4096)

    # 异常：优先乱码，其次重复，再次长度异常
    def score(r):
        s_ = r["bad_ratio"] * 10 + r["rep4"] + (0.5 if r["len"] < 50 else 0) + r["moji"] * 0.01
        return s_
    ranked = sorted(pool_idx, key=lambda i: score(res[i]), reverse=True)
    anomalies = []
    for i in ranked[:40]:
        r = res[i]
        if r["bad_ratio"] >= 0.01 or r["rep4"] >= 0.35 or r["len"] < 50 or r["ufffd"] > 0:
            anomalies.append({"idx": i, **{k: r[k] for k in ("len", "chars", "rep4", "bad_ratio", "ufffd", "moji", "head")}})
        if len(anomalies) >= 3:
            break
    if len(anomalies) < 3:  # 没有明显异常时给出最差的 3 条
        for i in ranked:
            if any(a["idx"] == i for a in anomalies):
                continue
            r = res[i]
            anomalies.append({"idx": i, **{k: r[k] for k in ("len", "chars", "rep4", "bad_ratio", "ufffd", "moji", "head")}})
            if len(anomalies) >= 3:
                break

    bad_counter = {}
    for r in smp:
        for c in r["bad_codes"]:
            bad_counter[c] = bad_counter.get(c, 0) + 1

    out[key] = {
        "dir": CUR_DIR,
        "shards": meta,
        "n_docs": n,
        "total_tokens": int(sum(m["tokens"] for m in meta)),
        "exact4096": exact4096,
        "sample_n": len(sample_idx),
        "pool_n": len(pool_idx),
        "avg_len": round(float(lens.mean()), 1),
        "min_len": int(lens.min()),
        "max_len": int(lens.max()),
        "median_len": float(np.median(lens)),
        "p95_len": float(np.percentile(lens, 95)),
        "rep4": round(float(rep.mean()), 4),
        "rep4_p95": round(float(np.percentile(rep, 95)), 4),
        "docs_rep4_gt30": int((rep > 0.30).sum()),
        "bad_ratio": round(total_bad / total_chars, 6) if total_chars else 0.0,
        "bad_docs_gt1pct": int((bad > 0.01).sum()),
        "cjk_ratio": round(total_cjk / total_chars, 4) if (cfg["zh"] and total_chars) else None,
        "chars_sampled": total_chars,
        "ufffd": sum(r["ufffd"] for r in smp),
        "moji": sum(r["moji"] for r in smp),
        "top_bad_codes": sorted(bad_counter.items(), key=lambda kv: -kv[1])[:8],
        "anomalies": anomalies[:3],
    }
    print(f"[done] {key}: docs={n} sample={len(sample_idx)} tokens_total={out[key]['total_tokens']}", file=sys.stderr)

print("===AUDIT_JSON===")
print(json.dumps(out, ensure_ascii=False))
print("===END_JSON===")
PY
