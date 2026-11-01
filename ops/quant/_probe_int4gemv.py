"""先验证「int4 GEMV 在 numba 上能不能真的快过 PyTorch fp32」——快不了就不往下写。

背景（2026-10-30 实测，见 `docs/evidence-20261030/decode_where.json`）：
500M 模型在 i7-1260P 上每 token 的 81% 时间在 `aten::mm`，而且已经吃到本机
内存流送上限的 ~85%（2.04 GB 权重 ÷ 26.6 GB/s ≈ 77 ms）。所以唯一的杠杆是
**少读字节**：int4 打包后权重只有 0.26 GB/token。

这个探针只回答一件事：手写 int4 GEMV（numba，parallel + prange）能不能跑赢
torch 的 fp32 GEMV。本机没有 cl.exe（不能编译 C++ 扩展），但装了 numba 0.67
（自带 LLVM），所以用 njit 写内核。

量化格式（group-wise affine，与 GPTQ 的常见设置同构）：
- 沿 `in` 维每 `G=64` 个元素一组，每组一个 `scale` 与 `zero`（fp32，存 fp32 图省事）；
- `q ∈ [0, 15]` 存成 uint8 的低/高半字节（偶数列 → 低半字节）；
- 反量化 `w ≈ (q - zero) * scale`。

跑法::

    python ops/quant/_probe_int4gemv.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from numba import njit, prange

G = 64  #: 每组元素数（int4 常用 64/128）


def quantize_int4(w: np.ndarray, g: int = G):
    """(out, in) fp32 → (packed (out, in//2) uint8, scale (out, in//g) f32, zero 同形)。

    分组沿 `in`；`in` 必须被 `g` 整除且为偶数（打包要求）。
    """
    out_dim, in_dim = w.shape
    assert in_dim % g == 0 and g % 2 == 0 and in_dim % 2 == 0
    wg = w.reshape(out_dim, in_dim // g, g).astype(np.float32)
    lo = wg.min(axis=2)
    hi = wg.max(axis=2)
    scale = (hi - lo) / 15.0
    scale[scale == 0] = 1e-8
    zero = lo / scale                     # 反量化：w = (q - zero) * scale
    q = np.rint(wg / scale[:, :, None] + zero[:, :, None])
    q = np.clip(q, 0, 15).astype(np.uint8)
    flat = q.reshape(out_dim, in_dim)
    packed = (flat[:, 0::2] | (flat[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale.astype(np.float32), zero.astype(np.float32)


@njit(cache=True, parallel=True, fastmath=True)
def int4_gemv(packed, scales, zeros, x, g):
    """x: (in,) fp32 → out: (out,) fp32。每行内按组累加，组内展开半字节。"""
    out_dim, half = packed.shape
    in_dim = half * 2
    n_groups = in_dim // g
    out = np.zeros(out_dim, dtype=np.float32)
    for o in prange(out_dim):
        acc = 0.0
        base = 0
        for gi in range(n_groups):
            s = scales[o, gi]
            z = zeros[o, gi]
            row_acc = 0.0
            for t in range(g // 2):
                b = packed[o, base + t]
                lo = b & 0x0F
                hi = (b >> 4) & 0x0F
                j = gi * g + t * 2
                row_acc += ((lo - z) * x[j] + (hi - z) * x[j + 1])
            acc += row_acc * s
            base += g // 2
        out[o] = acc
    return out


def dequant(packed: np.ndarray, scales: np.ndarray, zeros: np.ndarray, g: int = G) -> np.ndarray:
    """参考实现：先把 int4 全部还原成 fp32（只用来查误差，不参与计时）。"""
    out_dim, half = packed.shape
    in_dim = half * 2
    flat = np.empty((out_dim, in_dim), dtype=np.float32)
    flat[:, 0::2] = (packed & 0x0F).astype(np.float32)
    flat[:, 1::2] = ((packed >> 4) & 0x0F).astype(np.float32)
    wg = flat.reshape(out_dim, in_dim // g, g)
    w = (wg - zeros[:, :, None]) * scales[:, :, None]
    return w.reshape(out_dim, in_dim)


def main() -> int:
    ap = argparse.ArgumentParser(description="int4 GEMV 探针：能不能跑赢 torch fp32")
    ap.add_argument("--out-dim", type=int, default=5120)
    ap.add_argument("--in-dim", type=int, default=5120)
    ap.add_argument("--iters", type=int, default=30)
    a = ap.parse_args()
    import torch

    torch.set_num_threads(12)
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((a.out_dim, a.in_dim)) * 0.02).astype(np.float32)

    t0 = time.perf_counter()
    packed, scales, zeros = quantize_int4(w)
    t_q = time.perf_counter() - t0
    w_deq = dequant(packed, scales, zeros)
    err = float(np.abs(w_deq - w).max())
    print(f"打包 (out={a.out_dim}, in={a.in_dim}) 用时 {t_q:.2f}s · 权重 "
          f"{w.nbytes/1e6:.1f} MB → {packed.nbytes/1e6:.1f} MB（{w.nbytes/packed.nbytes:.1f}×）"
          f" · 单元素最大误差 {err:.5f}")

    x = (rng.standard_normal(a.in_dim) * 1.0).astype(np.float32)
    ref = w_deq @ x
    got = int4_gemv(packed, scales, zeros, x, G)
    print(f"内核与反量化参考的一致性：最大绝对差 {np.abs(got - ref).max():.6f}"
          f"（相对 {np.abs(got - ref).max()/max(1e-9, np.abs(ref).max()):.2e}）")

    for _ in range(3):
        int4_gemv(packed, scales, zeros, x, G)          # 预热 JIT
    t0 = time.perf_counter()
    for _ in range(a.iters):
        int4_gemv(packed, scales, zeros, x, G)
    ms_i4 = (time.perf_counter() - t0) / a.iters * 1000

    wt = torch.from_numpy(w)
    xt = torch.from_numpy(x)
    for _ in range(5):
        y = wt @ xt
    t0 = time.perf_counter()
    for _ in range(a.iters):
        y = wt @ xt
    ms_f32 = (time.perf_counter() - t0) / a.iters * 1000

    wtb = wt.to(torch.bfloat16)
    xtb = xt.to(torch.bfloat16)
    for _ in range(5):
        yb = wtb @ xtb
    t0 = time.perf_counter()
    for _ in range(a.iters):
        yb = wtb @ xtb
    ms_bf16 = (time.perf_counter() - t0) / a.iters * 1000

    print(f"\nGEMV {a.out_dim}x{a.in_dim}：")
    print(f"  torch fp32  {ms_f32:6.2f} ms · {w.nbytes/1e9/(ms_f32/1000):5.1f} GB/s")
    print(f"  torch bf16  {ms_bf16:6.2f} ms · {w.nbytes/2/1e9/(ms_bf16/1000):5.1f} GB/s")
    print(f"  numba int4  {ms_i4:6.2f} ms · {packed.nbytes/1e9/(ms_i4/1000):5.1f} GB/s"
          f" · 相对 fp32 {ms_f32/ms_i4:.2f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
