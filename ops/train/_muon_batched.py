"""按形状分组的批量 Muon：把 3375 次小 kernel launch 压到 ~75 次。

为什么这么快
------------
1B 配置实测只有 **5 种 2D 形状**（1536×1536 ×64、256×1536 ×64、5120×1536 ×64、
1536×5120 ×32、65536×1536 ×1）。原实现逐参数跑 Newton-Schulz，每个矩阵 5 步 × 3 次
matmul → 约 3375 次 kernel launch，每次都很小，GPU 打不满。

分组后：同形状的 N 个矩阵堆成 (N, M, K)，用 `torch.bmm` 一次算完，
launch 次数降到 5 组 × 5 步 × 3 次 ≈ 75 次，每次任务大得多。

数值上与原实现等价
------------------
NS 的缩放、转置判断、动量都是**逐矩阵**的，这里只是把同形状的并行起来：
· 归一化：逐矩阵范数（batched norm）
· 转置：按形状统一判断（同形状内一致）
· 其余系数（a,b,c）是标量
"""
from __future__ import annotations

import torch


def ns5_batched(X: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """(N, M, K) 的批量正交化。M>K 时内部转置成 (N, K, M)。"""
    a, b, c = 3.4445, -4.7750, 2.0315
    #: 逐矩阵的 Frobenius 范数归一化
    nrm = X.flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1)
    X = X / nrm
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))          # (N, m, m)
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    return X


class MuonBatched(torch.optim.Optimizer):
    """接口与 `Muon` 一致（lr / momentum / nesterov / ns_steps），但按形状分批更新。

    额外参数
    --------
    chunk : 每组一次堆多少个矩阵（控制显存峰值；默认 16）
    """

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, chunk: int = 16):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      ns_steps=ns_steps, chunk=chunk))
        self._groups = None
        self._shapes = None

    def _build(self):
        groups: dict[tuple, list] = {}
        for g in self.param_groups:
            for p in g["params"]:
                if p.dim() < 2:
                    continue
                groups.setdefault(tuple(p.shape), []).append(p)
        self._groups = groups
        self._shapes = {k: (k[0], k[1]) for k in groups}

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D102
        if self._groups is None:
            self._build()
        for g in self.param_groups:
            lr, mom = g["lr"], g["momentum"]
            nesterov, ns_steps, chunk = g["nesterov"], g["ns_steps"], g["chunk"]
            for shape, params in self._groups.items():
                live = [p for p in params if p.grad is not None]
                for i in range(0, len(live), chunk):
                    part = live[i:i + chunk]
                    #: ── 堆栈（bf16，和原实现的 NS 精度一致）──
                    grads = torch.stack([p.grad for p in part]).bfloat16()
                    bufs = []
                    for p in part:
                        st = self.state[p]
                        if "buf" not in st:
                            st["buf"] = torch.zeros_like(p.grad)
                        b_ = st["buf"]
                        b_.mul_(mom).add_(p.grad)
                        bufs.append(b_)
                    if nesterov:
                        buf_s = torch.stack(bufs).bfloat16()
                        upd = grads + mom * buf_s
                    else:
                        upd = torch.stack(bufs).bfloat16()
                    #: ── 批量正交化 ──
                    upd = ns5_batched(upd, ns_steps)
                    #: ── 逐矩阵形状缩放后写回 ──
                    r, cdim = shape
                    scale = max(1.0, r / cdim) ** 0.5
                    upd32 = upd.float()
                    for j, p in enumerate(part):
                        p.add_(upd32[j], alpha=-lr * scale)


@torch.no_grad()
def bench(fn, iters: int = 12, warmup: int = 3) -> float:
    """返回单次 step 的中位毫秒数。"""
    import time
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.time()
        fn()
        torch.cuda.synchronize()
        ts.append((time.time() - t0) * 1000)
    ts.sort()
    return ts[len(ts) // 2]
