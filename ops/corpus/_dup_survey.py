#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""抽样测各桶的**文档间重复率**（防"小复读机"第一步）。

做法
----
corpus-v20 的分片是 uint16 token 流（EOS=1 分篇）。每个 profile 抽最多 2000 篇：
1. 取每篇前 512 token 算 5-gram；用 32 个固定置换做 MinHash 签名；
2. LSH：8 band × 4 row，落在同一 bucket 的对子记为候选；
3. 候选对再精确比 Jaccard（阈值 0.5/0.8 两档）。

输出：每个 profile 的重复率（候选对里 Jaccard≥0.8 的占比），按重复率排序。
"""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path("/root/autodl-tmp/corpus-v20")
OUT = pathlib.Path("/root/autodl-tmp/_dup_report.json")
SAMPLE = 2000
PERM = 32
BAND, ROW = 8, 4        # 8 * 4 = 32
BIG = np.uint64(0xFFFFFFFFFFFFFFFF)
RNG = np.random.default_rng(20261101)
SEEDS = RNG.integers(0, 2**32, size=PERM, dtype=np.uint64)


def read_docs(bin_path: pathlib.Path, want: int) -> list[np.ndarray]:
    docs: list[list[int]] = []
    cur: list[int] = []
    with open(bin_path, "rb") as f:
        while len(docs) < want:
            buf = f.read(1 << 22)
            if not buf:
                break
            a = np.frombuffer(buf[: len(buf) // 2 * 2], dtype=np.uint16)
            for tok in a:
                if tok == 1:          # EOS 分篇
                    if cur:
                        docs.append(cur)
                        cur = []
                    if len(docs) >= want:
                        break
                else:
                    cur.append(int(tok))
    if cur and len(docs) < want:
        docs.append(cur)
    return [np.asarray(d[:512], dtype=np.int64) for d in docs if len(d) >= 64]


def minhash(doc: np.ndarray) -> np.ndarray:
    grams = {hash(doc[i:i + 5].tobytes()) & 0xFFFFFFFF for i in range(len(doc) - 4)}
    if not grams:
        return np.full(PERM, BIG, dtype=np.uint64)
    g = np.fromiter((x for x in grams), dtype=np.uint64, count=len(grams))
    h = np.empty((PERM, g.size), dtype=np.uint64)
    for i in range(PERM):
        h[i] = (g * np.uint64(SEEDS[i] | 1) + np.uint64(SEEDS[i] >> 1)) & BIG
    return h.min(axis=1)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    ga = {hash(a[i:i + 5].tobytes()) & 0xFFFFFFFF for i in range(len(a) - 4)}
    gb = {hash(b[i:i + 5].tobytes()) & 0xFFFFFFFF for i in range(len(b) - 4)}
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def main() -> int:
    profs = [p for p in sorted(ROOT.iterdir()) if p.is_dir() and not p.name.startswith("_")]
    report = {}
    for prof in profs:
        bins = sorted(prof.glob("*.bin"))[:1]
        if not bins:
            continue
        docs = read_docs(bins[0], SAMPLE)
        if len(docs) < 50:
            continue
        sig = np.stack([minhash(d) for d in docs])
        n = len(docs)
        #: LSH 候选对
        cand = set()
        for b in range(BAND):
            band = sig[:, b * ROW:(b + 1) * ROW]
            keys = {}
            for i in range(n):
                k = band[i].tobytes()
                keys.setdefault(k, []).append(i)
            for lst in keys.values():
                if len(lst) > 1:
                    for i in range(len(lst)):
                        for j in range(i + 1, len(lst)):
                            cand.add((lst[i], lst[j]))
        hi = lo = 0
        for (i, j) in cand:
            jc = jaccard(docs[i], docs[j])
            if jc >= 0.8:
                hi += 1
            elif jc >= 0.5:
                lo += 1
        report[prof.name] = {"docs": n, "cand": len(cand), "dup80": hi, "dup50": lo,
                             "rate80": round(hi / max(n, 1), 4)}
        print(f"{prof.name:<18} 抽 {n:>5} 篇 · 候选 {len(cand):>6} · "
              f"J≥0.8 {hi:>5}（{hi / max(n, 1):.1%}）· J≥0.5 {lo:>5}", flush=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = sorted(report.items(), key=lambda kv: -kv[1]["rate80"])[:8]
    print("\n重复率最高的 8 个桶：")
    for k, v in bad:
        print(f"  {k:<18}{v['rate80']:.1%}（{v['dup80']}/{v['docs']}）")
    print(f"\n→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
