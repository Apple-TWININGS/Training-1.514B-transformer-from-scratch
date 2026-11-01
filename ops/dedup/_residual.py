# -*- coding: utf-8 -*-
"""R5 残余率（B 审计指出：原 phase_verify 根本没实现这一项）

做法：
  ① 从**保留下来的**文档里 1/64 抽样
  ② 用修好的 bottom-k 估计量（集合交集/k）建 LSH（8 带 × 4）
  ③ 候选对按 est 分档统计，est ≥ 0.8 的**回读原文精确核**（受限数量）
  ④ 报告：intra / cross 残余率 + 抽样功效（(n/N)² 口径）

输出 /root/dedup5/residual.json
"""
import json
import os
import pathlib

import numpy as np

WORK = pathlib.Path("/root/dedup5")
T = pathlib.Path("/root/autodl-tmp")
CORPUS = os.environ.get("DEDUP_CORPUS", "corpus-v17")
KMIN, BANDS, ROWS = 32, 8, 4
SAMPLE = 64          # 1/64
EXACT_N = 500        # 精确核最多 500 对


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
    pnames = meta["prof_names"]

    idx = np.flatnonzero(keep)[::SAMPLE]
    print(f"保留 {int(keep.sum()):,} 篇 → 1/{SAMPLE} 抽样 {len(idx):,} 篇")

    # LSH
    buckets = {}
    for i in idx:
        for b in range(BANDS):
            key = (b, tuple(int(x) for x in mh[i, b * ROWS:(b + 1) * ROWS]))
            buckets.setdefault(key, []).append(int(i))
    pairs = []
    for key, lst in buckets.items():
        if len(lst) < 2:
            continue
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                a, b2 = lst[x], lst[y]
                pairs.append((a, b2) if a < b2 else (b2, a))
    print(f"LSH 候选对 {len(pairs):,}")

    bands = {"0.8-0.9": 0, "0.9-0.95": 0, "0.95-1.0": 0}
    intra = cross = 0
    for a, b2 in pairs:
        est = np.intersect1d(mh[a], mh[b2]).size / KMIN
        if est < 0.8:
            continue
        if est < 0.9:
            bands["0.8-0.9"] += 1
        elif est < 0.95:
            bands["0.9-0.95"] += 1
        else:
            bands["0.95-1.0"] += 1
        if prof[a] == prof[b2]:
            intra += 1
        else:
            cross += 1

    # 精确核（随机 EXACT_N 对）
    cand = [(a, b2) for a, b2 in pairs
            if np.intersect1d(mh[a], mh[b2]).size / KMIN >= 0.8][:EXACT_N]
    by_file = {}
    for a, b2 in cand:
        by_file.setdefault(int(fno[a]), set()).add(int(a))
        by_file.setdefault(int(fno[b2]), set()).add(int(b2))
    grams = {}
    for fi, docs in by_file.items():
        with open(files[fi][2], "rb") as f:
            for i in sorted(docs, key=lambda x: int(boff[x])):
                f.seek(int(boff[i]))
                arr = np.frombuffer(f.read(int(ntok[i]) * 2), dtype=np.uint16)
                q = arr.astype(np.uint64)
                h = np.zeros(max(0, len(arr) - 15), dtype=np.uint64)
                for k in range(16):
                    h = h * np.uint64(1000003) + q[k:k + len(h)]
                grams[i] = np.unique(h)
    exact = [jacc(grams.get(a, np.zeros(0, np.uint64)),
                  grams.get(b2, np.zeros(0, np.uint64))) for a, b2 in cand]
    exact = np.asarray(exact) if exact else np.zeros(0)
    ge80 = int((exact >= 0.8).sum())

    res = {
        "corpus": CORPUS,
        "kept_docs": int(keep.sum()),
        "sampled_docs": int(len(idx)),
        "sample_rate": f"1/{SAMPLE}",
        "lsh_pairs": len(pairs),
        "est_ge_0.8_pairs": intra + cross,
        "intra_pairs": intra,
        "cross_pairs": cross,
        "bands": bands,
        "exact_checked": int(len(exact)),
        "exact_ge_0.8": ge80,
        "exact_fp_rate": (1 - ge80 / max(1, len(exact))) if len(exact) else None,
        "residual_rate_upper": (intra + cross) / max(1, len(idx)),
        "power_note": ("抽样功效按 (n/N)^2：大 profile 单篇检出概率极低，"
                       "所以残余率只能当下界读，不能当'干净'的证据。"),
    }
    (WORK / "residual.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
