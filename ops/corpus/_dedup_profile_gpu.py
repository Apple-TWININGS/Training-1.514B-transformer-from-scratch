#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""对**单个桶**做近重去重（GPU · MinHash + LSH + 并查集）。

用法（002）：
    CUDA_VISIBLE_DEVICES=0 python _dedup_profile_gpu.py --profile md_code

产出
----
* `shard` 里每篇文档的 keep 掩码：`/root/v21/masks/<profile>/dedup_keep.npy`（bool）
* 统计：删掉多少篇、占多少 token、聚类数
说明
----
只做**文档级**去重；同簇保留**最长**那篇（信息最全）。
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import torch

ROOT = pathlib.Path("/root/autodl-tmp/corpus-v20")
MASK = (1 << 31) - 1
PERM = 32
BAND, ROW = 16, 2          #: 16 band × 2 row，recall 更高（去重宁可多杀）
LEN = 512
DEV = torch.device("cuda")


def load_docs(bin_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """返回 (docs 矩阵 n×LEN, 每篇长度)。"""
    data = np.fromfile(bin_path, dtype=np.uint16)
    docs, starts = [], []
    idx = np.flatnonzero(data == 1)
    prev = 0
    for i in idx:
        seg = data[prev:i]
        prev = i + 1
        if len(seg) >= 64:
            docs.append(seg[:LEN])
            starts.append(len(seg))
    n = len(docs)
    m = np.zeros((n, LEN), dtype=np.int64)
    for i, d in enumerate(docs):
        m[i, : len(d)] = d
    return m, np.asarray(starts, dtype=np.int64)


def signatures(x: np.ndarray, batch: int = 8192) -> np.ndarray:
    rng = np.random.default_rng(20261101)
    A = torch.from_numpy(rng.integers(1, MASK, PERM).astype(np.int64)).to(DEV)
    B = torch.from_numpy(rng.integers(0, MASK, PERM).astype(np.int64)).to(DEV)
    P = torch.tensor([1, 31, 961, 29791, 923521], dtype=torch.int64, device=DEV)
    out = np.empty((x.shape[0], PERM), dtype=np.int32)
    for s in range(0, x.shape[0], batch):
        xb = torch.from_numpy(x[s:s + batch]).to(DEV)
        g = (xb[:, :-4] * P[0] + xb[:, 1:-3] * P[1] + xb[:, 2:-2] * P[2]
             + xb[:, 3:-1] * P[3] + xb[:, 4:] * P[4]) & MASK
        v = ((xb[:, :-4] > 0) & (xb[:, 1:-3] > 0) & (xb[:, 2:-2] > 0)
             & (xb[:, 3:-1] > 0) & (xb[:, 4:] > 0))
        g = torch.where(v, g, torch.full_like(g, MASK))
        for i in range(PERM):
            out[s:s + batch, i] = ((g * A[i] + B[i]) & MASK).min(dim=1).values.cpu().numpy()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    a = ap.parse_args()
    bins = sorted((ROOT / a.profile).glob("*.bin"))
    if not bins:
        print("没有分片:", a.profile)
        return 1
    x, lens = load_docs(bins[0])
    n = x.shape[0]
    print(f"{a.profile}: {n:,} 篇 · 总 token {lens.sum():,}", flush=True)
    sig = signatures(x)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for b in range(BAND):
        band = sig[:, b * ROW:(b + 1) * ROW]
        key = band[:, 0].astype(np.int64) * (1 << 20) + band[:, 1].astype(np.int64)
        order = np.argsort(key)
        ks = key[order]
        i = 0
        while i < n:
            j = i + 1
            while j < n and ks[j] == ks[i]:
                j += 1
            if j - i > 1:
                base = order[i]
                for k in range(i + 1, j):
                    union(int(base), int(order[k]))
            i = j
    roots = np.array([find(i) for i in range(n)])
    #: 每簇留最长的一篇
    keep = np.ones(n, dtype=bool)
    for r in np.unique(roots):
        idx = np.flatnonzero(roots == r)
        if idx.size <= 1:
            continue
        best = idx[np.argmax(lens[idx])]
        keep[idx] = False
        keep[best] = True
    out = pathlib.Path(f"/root/v21/masks/{a.profile}")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "dedup_keep.npy", keep)
    kept_tok = int(lens[keep].sum())
    print(f"删 {int((~keep).sum()):,} 篇（{(~keep).mean():.1%}）· "
          f"保留 {int(keep.sum()):,} 篇 · token {kept_tok:,} / {int(lens.sum()):,} "
          f"（{kept_tok / max(int(lens.sum()), 1):.1%}）→ {out}/dedup_keep.npy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
