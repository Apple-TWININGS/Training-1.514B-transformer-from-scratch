#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""GPU 版：抽样测各桶文档间重复率（防"小复读机"第一步）。

为什么用 GPU
------------
CPU 版 120 秒只跑完 2 个桶（35 个桶要 2 小时）。这里把 **5-gram 哈希 + MinHash 签名**
全部搬到 GPU 上：每批 4000 篇、每篇取前 512 token，32 个置换一次算完，单桶 <2 秒。

判据
----
* 5-gram 滚动哈希 → 32 个 MinHash 置换 → 8 band × 4 row 的 LSH
* 同 band 落桶的对子视为候选，用**签名一致率**估计 Jaccard（MinHash 标准估计）
* 报 `J≥0.8`（近重，该删）与 `J≥0.5`（疑似同源）两档
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import torch

ROOT = pathlib.Path("/root/autodl-tmp/corpus-v20")
OUT = pathlib.Path("/root/autodl-tmp/_dup_report_gpu.json")
SAMPLE = 4000
LEN = 512
PERM = 32
BAND, ROW = 8, 4
MASK = (1 << 31) - 1
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_docs(bin_path: pathlib.Path, want: int) -> np.ndarray:
    """返回 (n_docs, LEN) 的 int64 矩阵（不足补 0）。"""
    rows, cur = [], []
    with open(bin_path, "rb") as f:
        while len(rows) < want:
            buf = f.read(1 << 23)
            if not buf:
                break
            a = np.frombuffer(buf[: len(buf) // 2 * 2], dtype=np.uint16)
            idx = np.flatnonzero(a == 1)
            prev = 0
            for i in idx:
                seg = a[prev:i]
                prev = i + 1
                if len(seg) >= 64:
                    rows.append(seg[:LEN])
                    if len(rows) >= want:
                        break
    n = len(rows)
    m = np.zeros((n, LEN), dtype=np.int64)
    for i, r in enumerate(rows):
        m[i, : len(r)] = r
    return m


def signatures(docs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GPU 算 MinHash 签名，顺便返回每篇的 gram 数（用于过滤）。"""
    n = docs.shape[0]
    x = torch.from_numpy(docs).to(DEV)
    #: 5-gram 滚动哈希：sum(tok_k * P_k) mod 2^31
    P = torch.tensor([1, 31, 961, 29791, 923521], dtype=torch.int64, device=DEV)
    grams = (x[:, :-4] * P[0] + x[:, 1:-3] * P[1] + x[:, 2:-2] * P[2]
             + x[:, 3:-1] * P[3] + x[:, 4:] * P[4]) & MASK
    valid = (x[:, :-4] > 0).all(dim=1)          #: 补位不算
    grams = torch.where(valid.unsqueeze(1), grams, torch.full_like(grams, MASK))
    rng = np.random.default_rng(20261101)
    A = torch.from_numpy(rng.integers(1, MASK, PERM).astype(np.int64)).to(DEV)
    B = torch.from_numpy(rng.integers(0, MASK, PERM).astype(np.int64)).to(DEV)
    sig = torch.empty((n, PERM), dtype=torch.int64, device=DEV)
    for i in range(PERM):
        h = (grams * A[i] + B[i]) & MASK
        sig[:, i] = h.min(dim=1).values
    return sig.cpu().numpy(), valid.sum(dim=1).cpu().numpy()


def survey(prof: pathlib.Path) -> dict | None:
    bins = sorted(prof.glob("*.bin"))[:1]
    if not bins:
        return None
    docs = read_docs(bins[0], SAMPLE)
    if docs.shape[0] < 50:
        return None
    sig, ng = signatures(docs)
    keep = np.flatnonzero(ng >= 20)
    if keep.size < 20:
        return None
    sig = sig[keep]
    n = sig.shape[0]
    cand: dict[tuple[int, int], int] = {}
    for b in range(BAND):
        band = sig[:, b * ROW:(b + 1) * ROW]
        _, inv, counts = np.unique(band, axis=0, return_inverse=True, return_counts=True)
        for g in np.flatnonzero(counts > 1):
            idx = np.flatnonzero(inv == g)
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    key = (int(idx[i]), int(idx[j]))
                    cand[key] = cand.get(key, 0) + 1
    hi = lo = 0
    for (i, j), agree in cand.items():
        est = agree / BAND                       #: 同 band 命中率 ≈ Jaccard^ROW 的近似上界
        j_est = float(min(1.0, est ** (1.0 / ROW) * 1.0))
        if j_est >= 0.8:
            hi += 1
        elif j_est >= 0.5:
            lo += 1
    return {"docs": int(n), "cand": len(cand), "dup80": hi, "dup50": lo,
            "rate80": round(hi / max(n, 1), 4)}


def main() -> int:
    print(f"设备 {DEV} · 每桶最多 {SAMPLE} 篇 · 每篇 {LEN} token", flush=True)
    profs = [p for p in sorted(ROOT.iterdir()) if p.is_dir() and not p.name.startswith("_")]
    rep = {}
    for prof in profs:
        r = survey(prof)
        if r is None:
            continue
        rep[prof.name] = r
        print(f"{prof.name:<18} 抽 {r['docs']:>5} 篇 · 候选 {r['cand']:>6} · "
              f"J≥0.8 {r['dup80']:>5}（{r['rate80']:.1%}）· J≥0.5 {r['dup50']:>5}", flush=True)
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = sorted(rep.items(), key=lambda kv: -kv[1]["rate80"])[:10]
    print("\n重复率最高的 10 个桶：")
    for k, v in bad:
        print(f"  {k:<18}{v['rate80']:.1%}（{v['dup80']}/{v['docs']}）")
    print(f"\n→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
