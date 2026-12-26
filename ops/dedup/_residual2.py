# -*- coding: utf-8 -*-
"""R5 残余率（numpy 带状哈希版，替代超时那版）

1/64 抽样 → 每带一个 uint64 带状哈希 → 排序相邻同桶 → 候选对按修好的估计量
（集合交集/k）分档；est≥0.8 的报告为残余，并抽 300 对回读原文精确核。
"""
import json
import os
import pathlib

import numpy as np

WORK = pathlib.Path("<HOME>/dedup5")
KMIN, BANDS, ROWS = 32, 8, 4
SAMPLE = 64
EXACT_N = 300


def jacc(a, b):
    if len(a) == 0 or len(b) == 0:
        return 0.0
    inter = int(np.intersect1d(a, b, assume_unique=True).size)
    return inter / (len(a) + len(b) - inter)


def main():
    z = np.load(WORK / "sig.npz")
    mh = z["minhash"]
    fno = z["file_no"]
    boff = z["byte_off"]
    ntok = z["ntok"]
    keep = np.load(WORK / "keep.npy")
    prof = np.load(WORK / "prof.npz")["prof"]
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    files = meta["files"]

    idx = np.flatnonzero(keep)[::SAMPLE]
    m = mh[idx].astype(np.uint64)
    print(f"保留 {int(keep.sum()):,} → 抽样 {len(idx):,}", flush=True)

    P = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F),
         np.uint64(0x165667B19E3779F9))
    cand = set()
    for b in range(BANDS):
        band = m[:, b * ROWS:(b + 1) * ROWS]
        hb = ((band[:, 0] * P[0]) ^ (band[:, 1] * P[1]) ^ (band[:, 2] * P[2])
              ^ band[:, 3])
        order = np.argsort(hb, kind="stable")
        hs = hb[order]
        pos = np.flatnonzero(hs[1:] == hs[:-1])
        for k in pos:
            a, c = int(idx[order[k]]), int(idx[order[k + 1]])
            cand.add((a, c) if a < c else (c, a))
        print(f"  带 {b+1} 同桶 {len(pos):,} · 候选 {len(cand):,}", flush=True)

    n_ge80 = intra = cross = 0
    bands = {"0.8-0.9": 0, "0.9-0.95": 0, "0.95-1.0": 0}
    picked = []
    for a, c in cand:
        est = np.intersect1d(mh[a], mh[c]).size / KMIN
        if est < 0.8:
            continue
        n_ge80 += 1
        if prof[a] == prof[c]:
            intra += 1
        else:
            cross += 1
        bands["0.8-0.9" if est < 0.9 else ("0.9-0.95" if est < 0.95 else "0.95-1.0")] += 1
        if len(picked) < EXACT_N:
            picked.append((a, c))

    # 精确核
    grams = {}
    by_file = {}
    for a, c in picked:
        by_file.setdefault(int(fno[a]), set()).add(int(a))
        by_file.setdefault(int(fno[c]), set()).add(int(c))
    for fi, docs in by_file.items():
        with open(files[fi][2], "rb") as f:
            for i in sorted(docs, key=lambda x: int(boff[x])):
                f.seek(int(boff[i]))
                arr = np.frombuffer(f.read(int(ntok[i]) * 2), dtype=np.uint16)
                q = arr.astype(np.uint64)
                n = max(0, len(arr) - 15)
                h = np.zeros(n, dtype=np.uint64)
                for k in range(16):
                    h = h * np.uint64(1000003) + q[k:k + n]
                grams[i] = np.unique(h)
    ex = [jacc(grams.get(a, np.zeros(0, np.uint64)),
               grams.get(c, np.zeros(0, np.uint64))) for a, c in picked]
    ex = np.asarray(ex) if ex else np.zeros(0)
    ge = int((ex >= 0.8).sum())

    res = {
        "kept_docs": int(keep.sum()),
        "sampled": int(len(idx)),
        "sample_rate": f"1/{SAMPLE}",
        "candidates": len(cand),
        "est_ge_0.8_pairs": n_ge80,
        "intra": intra, "cross": cross,
        "bands": bands,
        "exact_checked": int(len(ex)),
        "exact_ge_0.8": ge,
        "exact_fp_rate": round(1 - ge / max(1, len(ex)), 4) if len(ex) else None,
        "residual_rate_sampled": round(n_ge80 / max(1, len(idx)), 6),
    }
    (WORK / "residual.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
