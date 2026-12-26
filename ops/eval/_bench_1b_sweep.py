#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""测 1.171B 在 002 上的吞吐：batch × torch.compile 扫描。

为什么自己写
------------
`_smoke_1b_051.py` 没有 compile 开关；而 flash-attn 已确认多余（`F.scaled_dot_product_attention`
在 A800 上自动走 FlashAttention-2 内置 kernel）。所以直接用 `models.gpt` 建模型，
分别测 `compile=关/开` × `bs=2/4/6`，给训练排期一个可信的 tok/s。

用法（在 002 上）：
    python _bench_1b_sweep.py --config config-1_5b.yaml --steps 8
"""
from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config-1_5b.yaml")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--vocab", type=int, default=65536)
    ap.add_argument("--d", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=23)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--bs-list", default="2,4,6")
    a = ap.parse_args()

    sys.path.insert(0, "<HOME>/repo")
    from models.gpt import GPT, GPTConfig

    cfg = GPTConfig(vocab_size=a.vocab, n_layer=a.layers, n_head=a.heads,
                    n_embd=a.d, block_size=a.seq)
    print(f"配置 d={a.d} L={a.layers} h={a.heads} vocab={a.vocab}", flush=True)

    for compile_on in (False, True):
        for bs in [int(x) for x in a.bs_list.split(",")]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = GPT(cfg).cuda()
            n_params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
            raw = model
            if compile_on:
                model = torch.compile(model, mode="max-autotune", dynamic=False)
            x = torch.randint(0, a.vocab, (bs, a.seq), device="cuda")
            y = torch.randint(0, a.vocab, (bs, a.seq), device="cuda")
            #: 预热 2 步（compile 首次编译也算在内，但单独计时）
            t_compile = 0.0
            try:
                for it in range(a.steps):
                    if it == 2:
                        torch.cuda.synchronize()
                        t0 = time.time()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(x)
                    logits = out[0] if isinstance(out, tuple) else out
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                           y.view(-1), ignore_index=-100)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                torch.cuda.synchronize()
                el = time.time() - t0
                tok = (a.steps - 2) * bs * a.seq / el
                peak = torch.cuda.max_memory_allocated() / 1e9
                print(f"compile={'on ' if compile_on else 'off'} bs={bs:<2} "
                      f"{tok:>10,.0f} tok/s · 峰值 {peak:.1f} GB", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"compile={'on ' if compile_on else 'off'} bs={bs:<2} 失败: "
                      f"{type(e).__name__}: {str(e)[:90]}", flush=True)
            del model, opt, raw
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
