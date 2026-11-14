# -*- coding: utf-8 -*-
"""对比三种配置的算力（单卡，同形状）：2026-11-15 06:40

  A 默认 compile            micro 3 · 无 AC   （已知 14,158 tok/s）
  B max-autotune            micro 3 · 无 AC
  C max-autotune + AC       micro 6 · 激活检查点
"""
from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402

CKPT = "/root/autodl-tmp/ckpt_31b_v2/latest.pt"


def build(ac: bool, mode: str):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    model = GPT500(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4,
                   hidden=5120, max_seq=4096, modern=True, tie=True)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    if ac:
        for blk in model.blocks:
            orig = blk.forward

            def wrapped(x, orig=orig):
                return checkpoint(orig, x, use_reentrant=False)
            blk.forward = wrapped
    return model.cuda()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--micro", type=int, default=3)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--ac", type=int, default=0)
    ap.add_argument("--mode", default="default")
    a = ap.parse_args()

    model = build(bool(a.ac), a.mode)
    if a.mode == "max-autotune":
        model = torch.compile(model, mode="max-autotune", dynamic=False)
    else:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True)
    toks = a.micro * a.seq
    x = torch.randint(0, 65536, (a.micro, a.seq), device="cuda")
    y = torch.randint(0, 65536, (a.micro, a.seq), device="cuda")
    print(f"micro {a.micro} · AC={bool(a.ac)} · mode={a.mode} · {toks:,} token/步", flush=True)

    ts = []
    for i in range(a.steps):
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        V = logits.size(-1)
        flat, tgt = logits.view(-1, V), y.view(-1)
        n = flat.size(0)
        cs = 4096
        loss = sum(F.cross_entropy(flat[j:j + cs].float(), tgt[j:j + cs], reduction="sum")
                   for j in range(0, n, cs)) / n
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
        if i >= 4:
            print(f"  step {i:>2} · {toks/ts[-1]:>9,.0f} tok/s · {ts[-1]*1000:.0f} ms · "
                  f"显存峰值 {torch.cuda.max_memory_allocated()/1024**3:.0f} GB", flush=True)
    tail = ts[5:]
    if tail:
        print(f"=== 平均（去预热）{toks/(sum(tail)/len(tail)):>9,.0f} tok/s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
