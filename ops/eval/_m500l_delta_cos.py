# -*- coding: utf-8 -*-
"""500M 各 SFT 臂之间的 delta 余弦（OPD 合并前的「方向门」）。

为什么要先算这个：`docs/bench/合并实验.md` 里**权重合并**已经被证伪（250M soup +2.0 点
落在噪声里、λ 放大越推越差、TIES 无用），336M 的补课臂 delta 余弦更是 0.98–0.99
（等于"每轮只朝同一方向再挪一点"）。OPD 是输出空间合并，理论上不要求线性模式连接，
但它能合并的也只是**不同方向**的能力 —— 所以先量方向，再决定要不要写蒸馏代码。

做法：全量 13 个 1.9 GB 的状态字典两两做点积太贵（内存 25 GB），
改用**固定随机抽样草图**：每个张量抽 k 个坐标（同 seed），用 k/N 缩放做无偏估计。
误差量级 1/sqrt(k)≈0.7%，判断 0.6 还是 0.95 足够。
"""
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

ROOTS = [r"C:\my_projects\checkpoints\m500l", r"C:\my_projects\checkpoints\S16_arms"]
REF = "M500L_S11.pt"
OUT = r"D:\from-laptop\_m500l_delta_cos.json"
K = 4096


def arms():
    files = {}
    for r in ROOTS:
        for p in pathlib.Path(r).glob("*.pt"):
            if p.stat().st_size > 1.5e9:          # 只要完整 SFT 权重，跳过 .latest
                files[p.name] = p
    if REF not in files:
        sys.exit(f"参考臂 {REF} 不在：{list(files)}")
    return files


def sketch(path):
    blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = blob.get("model") or blob
    vecs = {}
    for i, (k, v) in enumerate(sd.items()):
        if not torch.is_tensor(v) or v.numel() < 1000 or not v.is_floating_point():
            continue
        flat = v.reshape(-1)
        n = flat.numel()
        take = min(K, n)
        rng = np.random.default_rng(10_000 + i)
        idx = np.sort(rng.choice(n, take, replace=False))
        arr = flat[idx].float().numpy().astype(np.float32)
        vecs[k] = (arr, n, take)
    return vecs


def main():
    files = arms()
    names = sorted(files)
    print(f"臂 {len(names)} 个：{names}", flush=True)
    t0 = time.time()
    sk = {}
    for n in names:
        t = time.time()
        sk[n] = sketch(files[n])
        print(f"  草图 {n:20s} 张量 {len(sk[n]):4d}  {time.time()-t:.0f}s", flush=True)

    # Gram（用抽样缩放）
    G = np.zeros((len(names), len(names)))
    for a, na in enumerate(names):
        for b in range(a, len(names)):
            nb = names[b]
            common = sk[na].keys() & sk[nb].keys()
            s = 0.0
            for k in common:
                va, n_, take = sk[na][k]
                vb = sk[nb][k][0]
                s += (n_ / take) * float(np.dot(va, vb))
            G[a, b] = G[b, a] = s

    ri = names.index(REF)
    ref_sq = G[ri, ri]
    deltas = {}
    for i, n in enumerate(names):
        d2 = G[i, i] - 2 * G[i, ri] + ref_sq
        deltas[n] = max(d2, 1e-12) ** 0.5

    print("\n== delta 相对参考臂 %s 的 L2 范数 ==" % REF)
    for n in names:
        print(f"  {n:22s} {deltas[n]:12.3f}")

    print("\n== delta 两两余弦（只列非参考臂） ==")
    others = [n for n in names if n != REF]
    print("      " + "".join(f"{n[:9]:>11s}" for n in others))
    cos = {}
    for i, na in enumerate(others):
        row = []
        ia = names.index(na)
        for nb in others:
            ib = names.index(nb)
            dij = G[ia, ib] - G[ia, ri] - G[ib, ri] + ref_sq
            c = dij / (deltas[na] * deltas[nb] + 1e-12)
            cos[(na, nb)] = float(c)
            row.append(f"{c:11.3f}")
        print(f"{na[:10]:>10s}" + "".join(row))

    vals = [v for (a, b), v in cos.items() if a != b]
    summary = {"ref": REF, "arms": names, "delta_norm": deltas,
               "cos": {f"{a}|{b}": v for (a, b), v in cos.items()},
               "cos_mean": float(np.mean(vals)), "cos_max": float(np.max(vals)),
               "cos_min": float(np.min(vals)), "k": K,
               "seconds": round(time.time() - t0, 1)}
    json.dump(summary, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n平均余弦 {summary['cos_mean']:.3f} · 最大 {summary['cos_max']:.3f} · 最小 {summary['cos_min']:.3f}")
    print("写出", OUT)


if __name__ == "__main__":
    main()
