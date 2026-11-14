# -*- coding: utf-8 -*-
"""纯计算基准：同形状 forward+backward，不接采样器、不写盘（2026-11-15 04:20）

用途：判断 14k tok/s 是「算力退化」还是「启动预热/采样长尾」。
"""
from __future__ import annotations

import argparse
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402

CKPT = "/root/autodl-tmp/ckpt_31b_v2/latest.pt"


def build():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"]
    cfg = dict((ck.get("meta") or {}).get("arch_cfg") or {})
    cfg.setdefault("d", 2304)
    cfg.setdefault("layers", 28)
    model = GPT500(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4,
                   hidden=5120, max_seq=4096, modern=True, tie=True)
    sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v.float()
          for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.cuda()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--micro", type=int, default=3)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--compile", type=int, default=1)
    a = ap.parse_args()

    model = build()
    if a.compile:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    toks = a.micro * a.seq
    x = torch.randint(0, 65536, (a.micro, a.seq), device="cuda")
    y = torch.randint(0, 65536, (a.micro, a.seq), device="cuda")
    print(f"micro {a.micro} × seq {a.seq} = {toks:,} token/步 · compile={bool(a.compile)}")

    for i in range(a.steps):
        t0 = time.time()
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)).float(), y.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        if i >= 5:                       #: 前 5 步是编译/预热
            print(f"  step {i:>2} · {toks/dt:>9,.0f} tok/s · {dt*1000:.0f} ms · "
                  f"loss {loss.item():.3f} · 显存 {torch.cuda.max_memory_allocated()/1024**3:.0f} GB",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
