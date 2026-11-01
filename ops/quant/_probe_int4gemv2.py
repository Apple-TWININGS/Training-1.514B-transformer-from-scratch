"""int4 GEMV 第二版：uint32 一次读 8 个 nibble，四个累加器打断依赖链。

第一版（`_probe_int4gemv.py`）结论：**bytes 少了 8×，速度只有 fp32 的 0.44×**——
因为每元素一次 uint8 索引 + 一次掩码 + 一次浮点乘加，全在标量 ALU 上，numba
的 `prange` 只并行而不向量化，等于把内存瓶颈换成了指令瓶颈。

这一版把三个都改掉：
1. 打包从 uint8 改成 **uint32（每字 8 个 nibble）**，行内 stride-1 顺序读；
2. 每字用 8 次移位/掩码取出 8 个码值，喂 **4 个独立累加器**（a0..a3），避免
   单累加器的串行依赖；
3. 组内 `g//8` 次迭代、无分支，指望 LLVM 把它们向量化成 vcvtdq2ps + vfmadd。

跑法::

    python ops/quant/_probe_int4gemv2.py --out-dim 5120 --in-dim 5120 --iters 30
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from numba import njit, prange

G = 64


def quantize_int4_u32(w: np.ndarray, g: int = G):
    """(out, in) fp32 → (packed (out, in//8) uint32, scale (out, in//g), zero 同形)。"""
    out_dim, in_dim = w.shape
    assert in_dim % g == 0 and g % 8 == 0
    wg = w.reshape(out_dim, in_dim // g, g).astype(np.float32)
    lo = wg.min(axis=2)
    hi = wg.max(axis=2)
    scale = (hi - lo) / 15.0
    scale[scale == 0] = 1e-8
    zero = lo / scale
    q = np.clip(np.rint(wg / scale[:, :, None] + zero[:, :, None]), 0, 15).astype(np.uint32)
    q = q.reshape(out_dim, in_dim)
    packed = np.zeros((out_dim, in_dim // 8), dtype=np.uint32)
    for k in range(8):                      # 第 k 个 nibble 落在第 k*4 位
        packed |= (q[:, k::8] & 0xF) << np.uint32(4 * k)
    return packed, scale.astype(np.float32), zero.astype(np.float32)


@njit(cache=True, parallel=True, fastmath=True)
def int4_gemv_u32(p32, scales, zeros, x, g):
    out_dim, words = p32.shape                 # words/行 = in_dim // 8
    n_groups = (p32.shape[1] * 8) // g
    out = np.zeros(out_dim, dtype=np.float32)
    for o in prange(out_dim):
        acc = 0.0
        wb = 0
        for gi in range(n_groups):
            s = scales[o, gi]
            z = zeros[o, gi]
            a0 = 0.0
            a1 = 0.0
            a2 = 0.0
            a3 = 0.0
            xb = gi * g
            for t in range(g // 8):
                w = p32[o, wb + t]
                j = xb + t * 8
                a0 += (np.float32(w & 0xF) - z) * x[j] + (np.float32((w >> 16) & 0xF) - z) * x[j + 4]
                a1 += (np.float32((w >> 4) & 0xF) - z) * x[j + 1] + (np.float32((w >> 20) & 0xF) - z) * x[j + 5]
                a2 += (np.float32((w >> 8) & 0xF) - z) * x[j + 2] + (np.float32((w >> 24) & 0xF) - z) * x[j + 6]
                a3 += (np.float32((w >> 12) & 0xF) - z) * x[j + 3] + (np.float32(w >> 28) - z) * x[j + 7]
            acc += (a0 + a1 + a2 + a3) * s
            wb += g // 8
        out[o] = acc
    return out


def dequant_u32(p32: np.ndarray, scales: np.ndarray, zeros: np.ndarray, g: int = G) -> np.ndarray:
    out_dim = p32.shape[0]
    in_dim = p32.shape[1] * 8
    flat = np.empty((out_dim, in_dim), dtype=np.float32)
    for k in range(8):
        flat[:, k::8] = ((p32 >> np.uint32(4 * k)) & np.uint32(0xF)).astype(np.float32)
    wg = flat.reshape(out_dim, in_dim // g, g)
    return ((wg - zeros[:, :, None]) * scales[:, :, None]).reshape(out_dim, in_dim)


def main() -> int:
    ap = argparse.ArgumentParser(description="int4 GEMV v2（uint32 打包 + 多累加器）")
    ap.add_argument("--out-dim", type=int, default=5120)
    ap.add_argument("--in-dim", type=int, default=5120)
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    import torch

    torch.set_num_threads(12)
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((a.out_dim, a.in_dim)) * 0.02).astype(np.float32)
    p32, scales, zeros = quantize_int4_u32(w)
    w_deq = dequant_u32(p32, scales, zeros)
    print(f"打包：{w.nbytes/1e6:.1f} MB → {p32.nbytes/1e6:.1f} MB（{w.nbytes/p32.nbytes:.1f}×）"
          f" · 单元素最大误差 {np.abs(w_deq - w).max():.5f}")

    x = rng.standard_normal(a.in_dim).astype(np.float32)
    ref = w_deq @ x
    got = int4_gemv_u32(p32, scales, zeros, x, G)
    print(f"一致性：最大绝对差 {np.abs(got - ref).max():.6f}")

    for _ in range(3):
        int4_gemv_u32(p32, scales, zeros, x, G)
    t0 = time.perf_counter()
    for _ in range(a.iters):
        int4_gemv_u32(p32, scales, zeros, x, G)
    ms_i4 = (time.perf_counter() - t0) / a.iters * 1000

    wt, xt = torch.from_numpy(w), torch.from_numpy(x)
    for _ in range(5):
        wt @ xt
    t0 = time.perf_counter()
    for _ in range(a.iters):
        wt @ xt
    ms_f32 = (time.perf_counter() - t0) / a.iters * 1000

    print(f"\nGEMV {a.out_dim}x{a.in_dim}：fp32 {ms_f32:5.2f} ms · "
          f"int4 {ms_i4:5.2f} ms · 相对 fp32 {ms_f32/ms_i4:.2f}× · "
          f"有效带宽 {w.nbytes/1e9/(ms_f32/1000):.1f} / {p32.nbytes/1e9/(ms_i4/1000):.1f} GB/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
