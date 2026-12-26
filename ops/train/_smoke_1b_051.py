#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""051 单卡 smoke：把 1B 架构真的建起来、跑几十步、报吞吐与显存。

为什么先跑这个
--------------
在把 20.6B token 的数据管线接上去之前，先确认三件事：
  1. `research/pretrain500.py` 的 GPT500 能在 A800 上**建起来且参数量对**（1,031,906,816）；
  2. 前反向跑得动、显存不炸、loss 会动（用随机 token，只看趋势不看数值）；
  3. 知道这台机器 1 卡的真实吞吐（token/s），后面估算 20.6B 要多少小时就靠它。

用法（在 051 上）
-----------------
    cd <HOME>/repo && python ops/train/_smoke_1b_051.py --steps 20 --bs 2 --seq 2048
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import torch
import yaml

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "config-1_5b.yaml"))
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--fp32", action="store_true", help="关掉 bf16 对照")
    args = ap.parse_args()

    cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8"))
    m = cfg["model"]
    print(f"config: {args.config}")
    print(f"model 段: {m}")

    from research.pretrain500 import GPT500  # noqa: PLC0415

    torch.manual_seed(0)
    t0 = time.time()
    model = GPT500(
        vocab=m["vocab"], d=m["d"], n_layer=m["n_layer"], n_head=m["n_head"],
        n_kv=m.get("n_kv", m["n_head"]), hidden=m["hidden"],
        max_seq=m.get("max_seq", 2048), modern=bool(m.get("modern", True)),
        tie=bool(m.get("tie", True)),
    ).cuda()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"参数量 {n_par:,}（建模型 {time.time() - t0:.1f}s）")
    print(f"显存（建完）{torch.cuda.memory_allocated() / 1e9:.2f} GB")

    use_bf16 = args.bf16 and not args.fp32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=True)
    model.train()
    print(f"精度 {'bf16 autocast' if use_bf16 else 'fp32'} · fused AdamW · "
          f"bs {args.bs} × seq {args.seq}")
    tok_per_step = args.bs * args.seq
    t_start = None
    losses = []
    for step in range(1, args.steps + 1):
        x = torch.randint(0, m["vocab"], (args.bs, args.seq + 1), device="cuda")
        inp, tgt = x[:, :-1], x[:, 1:]
        t1 = time.time()
        #: ⚠️ `GPT500.forward(idx, past=None, use_cache=False)` **只返回 logits**，不内部算 loss
        #: （2026-10-30 踩过：把 targets 当第二个位置参数传进去会被当成 past，报 IndexError）。
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(inp)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t1
        losses.append(float(loss.detach()))
        if step == args.warmup:
            t_start = time.time()
        tps = tok_per_step / dt
        print(f"  step {step:>3} loss {losses[-1]:.4f} · {dt * 1000:.0f} ms · "
              f"{tps:,.0f} tok/s · 峰值显存 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB",
              flush=True)

    if t_start is not None:
        el = time.time() - t_start
        n = (args.steps - args.warmup) * tok_per_step
        print(f"\n稳态吞吐 {n / el:,.0f} token/s（{args.steps - args.warmup} 步平均）")
        print(f"按这个速度：20.6B token ≈ {20.6e9 / (n / el) / 3600:.1f} 小时（单卡）")
    print(f"loss 首/末：{losses[0]:.3f} → {losses[-1]:.3f}")
    print(f"峰值显存 {torch.cuda.max_memory_allocated() / 1e9:.2f} GB / "
          f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
