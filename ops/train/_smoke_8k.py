# -*- coding: utf-8 -*-
"""8K 冒烟（2026-11-22）：按**主跑的真实设置**（bf16 autocast + 梯度检查点）测 seq 8192。

为什么随机初始化：显存/吞吐只取决于架构与形状。
主跑设置（`ops/train/_train_1b_v2.py`）：`torch.amp.autocast(cuda, bfloat16)` + `model.grad_ckpt = True`。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, "<HOME>/cmp")
import torch  # noqa: E402
from research.pretrain500 import GPT500  # noqa: E402

ARCH = dict(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120,
            max_seq=8192, modern=True, tie=True)


def run(seq: int, accum: int, theta: float, grad_ckpt: bool, bf16: bool) -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = GPT500(**ARCH, rope_theta=theta).cuda()
    model.grad_ckpt = grad_ckpt
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    x = torch.randint(0, 65536, (1, seq), device="cuda")
    y = torch.randint(0, 65536, (1, seq), device="cuda")
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for _ in range(accum):
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if bf16 else torch.no_grad()
        with ctx:
            logits = model(x)
            logits = logits[0] if isinstance(logits, tuple) else logits
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)).float(), y.view(-1))
        loss.backward()
    opt.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9
    tok = seq * accum
    print(f"seq={seq} accum={accum} theta={theta:g} ckpt={grad_ckpt} bf16={bf16} · "
          f"loss {loss.item():.3f} · 峰值 {peak:.1f} GB · {dt:.1f}s · "
          f"{tok/dt/1000:.1f}k tok/s · 0.5B 需 {0.5e9/(tok/dt)/3600:.1f} h", flush=True)
    del model, opt, x, y, logits, loss
    torch.cuda.empty_cache()


if __name__ == "__main__":
    cases = [
        (8192, 1, 40000.0, True, True),    # 主跑真实设置
        (8192, 2, 40000.0, True, True),    # accum 2 看还有多少余量
        (8192, 1, 40000.0, True, False),   # 关 bf16 对比
    ]
    for seq, accum, theta, ck, bf in cases:
        try:
            run(seq, accum, theta, ck, bf)
        except torch.cuda.OutOfMemoryError as exc:
            print(f"seq={seq} accum={accum} ckpt={ck} bf16={bf} OOM: {str(exc)[:100]}", flush=True)
            torch.cuda.empty_cache()
