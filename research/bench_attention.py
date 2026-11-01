"""``research/bench_attention.py`` —— 手写注意力 vs SDPA：时间与显存。

这是 P1-1 的依据（见 ``docs/engineering-roadmap.md`` §7）。

手写路径 ``q @ kᵀ + softmax`` 会物化 ``(B, H, T, T)`` 注意力矩阵：fp32 下
``B=32, H=12, T=1024`` 单层即 **1.6 GB**，而且这还只是"分数矩阵"，softmax 前后
各有一份，反向还要再存一份 → 放大模型时直接 OOM。``F.scaled_dot_product_attention``
在 CUDA 上走 flash-attention，该矩阵**自始至终不落地**。

用法::

    python -m research.bench_attention
    python -m research.bench_attention --device cuda
"""

from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from console_utf8 import enable_utf8_output

# 三档规模：S / M / L（见 docs/engineering-roadmap.md 2.1）
CONFIGS = [
    ("S", 8, 6, 512),    # B, H, T
    ("M", 16, 8, 1024),
    ("L", 32, 12, 1024),
]


def score_matrix_gib(batch: int, heads: int, ctx: int, dtype_bytes: int = 4) -> float:
    """手写路径物化的 (B,H,T,T) 分数矩阵大小（GiB）。"""
    return batch * heads * ctx * ctx * dtype_bytes / 1024**3


class ManualAttention(nn.Module):
    """教学/参考实现：显式物化注意力矩阵。"""

    def forward(self, q, k, v):
        hd = q.size(-1)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))
        T = q.size(-2)
        tril = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
        att = att.masked_fill(~tril, float("-inf"))
        att = F.softmax(att, dim=-1)
        return att @ v


class SdpaAttention(nn.Module):
    """生产实现：不物化注意力矩阵。"""

    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def timeit(fn, iters: int = 3) -> float:
    """返回平均单次耗时（秒）。首次调用作为预热丢弃。"""
    fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters


def main() -> None:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="注意力实现基准")
    ap.add_argument("--device", default=None, help="cpu / cuda")
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"device = {device}")
    if device.type == "cpu":
        print("注：本机无 CUDA。SDPA 的 flash-attention 内核只在 CUDA 上启用，")
        print("    CPU 上两种实现都受算力限制，时间差距不能代表 GPU 表现。")
        print("    但**显存/内存**结论与设备无关 —— 手写路径必然物化那个矩阵。")
    print()

    print("=== 手写路径必须物化的分数矩阵大小（fp32）===")
    print(f"{'档':<4}{'B':>4}{'H':>4}{'T':>6}{'矩阵':>12}{'softmax后总计':>16}")
    for name, b, h, t in CONFIGS:
        gib = score_matrix_gib(b, h, t)
        print(f"{name:<4}{b:>4}{h:>4}{t:>6}{gib:>10.2f}GB{gib * 2:>14.2f}GB")
    print("（softmax 前后各一份；反向传播还需再存一份中间量）")
    print()

    print("=== 实测（仅跑得动的档位）===")
    print(f"{'档':<4}{'手写(s)':>12}{'SDPA(s)':>12}{'加速比':>10}")
    for name, b, h, t in CONFIGS:
        # CPU 上大档会非常慢；>0.5GB 的分数矩阵直接跳过实跑
        if score_matrix_gib(b, h, t) > 0.5:
            print(f"{name:<4}{'跳过':>12}{'跳过':>12}{'——':>10}   (矩阵过大，CPU 上不实跑)")
            continue
        hd = 64
        q = torch.randn(b, h, t, hd, device=device)
        k = torch.randn(b, h, t, hd, device=device)
        v = torch.randn(b, h, t, hd, device=device)
        manual, sdpa = ManualAttention(), SdpaAttention()
        with torch.no_grad():
            tm = timeit(lambda: manual(q, k, v), args.iters)
            ts = timeit(lambda: sdpa(q, k, v), args.iters)
        print(f"{name:<4}{tm:>12.4f}{ts:>12.4f}{tm / ts:>9.2f}x")

    print()
    print("=== 数值等价性 ===")
    b, h, t, hd = 4, 4, 256, 64
    q = torch.randn(b, h, t, hd, device=device)
    k = torch.randn(b, h, t, hd, device=device)
    v = torch.randn(b, h, t, hd, device=device)
    with torch.no_grad():
        a = ManualAttention()(q, k, v)
        c = SdpaAttention()(q, k, v)
    print(f"  最大绝对误差: {(a - c).abs().max().item():.3e}")
    print(f"  等价 (atol=1e-5): {torch.allclose(a, c, atol=1e-5)}")


if __name__ == "__main__":
    main()
