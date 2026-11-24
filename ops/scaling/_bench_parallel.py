# -*- coding: utf-8 -*-
"""并行策略基准：DDP vs FSDP2（之后可扩 ZeRO-3 / TP）。

用途：在同一模型、同一 batch、同样步数下比较
  - tokens/s 与 MFU（6ND 口径，含 attention 二次项修正可选）
  - 每卡峰值显存
  - FSDP2 的分片/全聚合开销

用法（单卡也能跑，world=1）：
  torchrun --nproc_per_node=1 ops/scaling/_bench_parallel.py --mode ddp  --steps 20
  torchrun --nproc_per_node=1 ops/scaling/_bench_parallel.py --mode fsdp2 --steps 20
  # 双卡（002 空闲时）：
  torchrun --nproc_per_node=2 ops/scaling/_bench_parallel.py --mode fsdp2 --steps 30

口径说明：
  * 数据用固定随机 token（不读语料），只测训练速度；
  * 模型默认 1.5B（d2304/L28/h16/kv4/hidden5120/vocab65536/tie），可 --arch 3b 换 3B 配置；
  * fp32 训练（与主训练一致），AdamW fused；MICRO×SEQ×WORLD 为每步 token 数。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch
import torch.distributed as dist
import torch.nn.functional as F

ARCHS = {
    "1.5b": dict(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120, max_seq=4096),
    "3b": dict(vocab=65536, d=3072, n_layer=30, n_head=24, n_kv=8, hidden=6144, max_seq=4096),
}
A800_PEAK = 312e12  #: BF16 dense；fp32 峰值按 1/2 算（物理峰值 78 TFLOPS 非张量核）


def build(arch):
    from research.pretrain500 import GPT500
    return GPT500(vocab=arch["vocab"], d=arch["d"], n_layer=arch["n_layer"],
                  n_head=arch["n_head"], n_kv=arch["n_kv"], hidden=arch["hidden"],
                  max_seq=arch["max_seq"], modern=True, tie=True)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ddp", "fsdp2", "zero3"], default="ddp")
    ap.add_argument("--arch", choices=list(ARCHS), default="1.5b")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--zero-stage", type=int, default=3)
    ap.add_argument("--compile", type=int, default=0, help="1=torch.compile（与主训练一致）")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)

    arch = ARCHS[a.arch]
    model = build(arch).cuda()
    if a.compile:
        model = torch.compile(model)
    engine = None
    if a.mode == "zero3":
        import deepspeed
        cfgs = {
            "zero3": {"zero_optimization": {"stage": a.zero_stage, "offload_optimizer": {"device": "none"}}},
        }
        ds_cfg = {"train_batch_size": a.micro * world, "train_micro_batch_size_per_gpu": a.micro,
                  "gradient_accumulation_steps": 1, "steps_per_print": 10 ** 9,
                  **cfgs["zero3"]}
        _opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95),
                                 weight_decay=0.1, fused=True)
        model, opt, _, _ = deepspeed.initialize(model=model, optimizer=_opt, config=ds_cfg)
        engine = model
    if a.mode == "fsdp2":
        from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
        from torch.distributed.device_mesh import init_device_mesh
        #: FSDP2：每个 transformer block 单独 shard，再 shard 根（embedding + head）
        for blk in model.blocks:
            fully_shard(blk)
        fully_shard(model)
    else:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])
    if engine is None:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95),
                                weight_decay=0.1, fused=True)

    g = torch.Generator(device="cuda").manual_seed(1234 + rank)
    x = torch.randint(0, arch["vocab"], (a.micro, a.seq), device="cuda", generator=g)

    torch.cuda.reset_peak_memory_stats()
    t0 = None
    for s in range(1, a.steps + 1):
        if engine is not None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = engine(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), x.view(-1))
            engine.backward(loss)
            engine.step()
        else:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), x.view(-1))
            loss.backward()
            opt.step()
        if s == a.warmup:
            torch.cuda.synchronize()
            t0 = time.time()
    torch.cuda.synchronize()
    dt = time.time() - t0
    tok = a.micro * a.seq * world * (a.steps - a.warmup)
    tps = tok / dt
    peak = torch.cuda.max_memory_allocated() / 1e9
    P = n_params(model)
    #: 6ND + attention 二次项（每 token 每层 4·d·seq）
    flops_tok = 6 * P + 4 * arch["d"] * a.seq * arch["n_layer"]
    mfu = flops_tok * tps / (world * A800_PEAK)  # bf16 autocast，峰值 312 TFLOPS/卡
    res = {"mode": a.mode, "arch": a.arch, "world": world, "micro": a.micro, "seq": a.seq,
           "params": P, "tok_s": round(tps, 1), "sec_per_step": round(dt / (a.steps - a.warmup), 3),
           "peak_gb": round(peak, 1), "mfu_pct": round(mfu * 100, 1)}
    if rank == 0:
        print(json.dumps(res, ensure_ascii=False))
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
