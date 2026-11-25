# -*- coding: utf-8 -*-
"""8K 上下文扩展：RoPE theta 放大 + 8192 序列继续预训练（CPT）。

背景
----
主模型 ctx=4096、RoPE theta=10000。扩到 8192 有两条主流路：
  A. **theta 放大 + 继续训练**（Llama-3.1 做法）：theta 10000 → 500000，用 8192 序列 CPT 200–300M token；
  B. **位置插值 PI**（cos(pos/2)）：训练量更小，但短上下文退化风险更高。
本脚本实现 A（推荐），`--method pi` 可切到 B 做对照。

实现
----
· 直接用 `research.pretrain500.GPT500`，构造时给 `max_seq=8192, rope_theta=<新值>`；
  RoPE 表是 non-persistent buffer，旧 4k ckpt 能直接 load（strict=False 只报警不报错）。
· 数据：corpus-v21 各 profile 的 `*-000.bin`（u16 token 流），按 8192 窗口切；
  只取长文 profile（books/novel/wiki/news 优先），避免短样本文档把 8k 浪费掉。
· 训练：bf16 autocast + AdamW fused + cosine（warmup 200），保存 ckpt 时把
  `max_seq / rope_theta / method` 写进 meta，评测脚本据此重建模型。

用法（002，单卡；建议 2 卡各跑一半 token 预算后合并，或单卡直接跑）：
  python ops/train/_ctx_extend_8k.py --init /root/autodl-tmp/ckpt_100p/base100p.pt \
      --out /root/autodl-tmp/ckpt_100p/base100p_8k.pt --tokens 200000000 \
      --profiles books_zh,books_v5,wiki_zh,novel --lr 2e-5
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402


def load_ckpt(path: str, max_seq: int, theta: float):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = ck["model"]
    for pref in ("module._orig_mod.", "module.", "_orig_mod."):
        if any(str(k).startswith(pref) for k in sd):
            sd = {k[len(pref):] if k.startswith(pref) else k: v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    m0 = ck.get("model") or {}
    lay = 0
    while f"blocks.{lay}.ln1.weight" in sd:
        lay += 1
    d = int(sd["tok_emb.weight"].shape[1])
    vocab = int(sd["tok_emb.weight"].shape[0])
    hidden = int(sd["blocks.0.mlp.w1.weight"].shape[0])
    head_dim = int(sd["blocks.0.attn.q_norm.weight"].shape[0])
    n_head = int(sd["blocks.0.attn.wq.weight"].shape[0] // head_dim)
    n_kv = int(sd["blocks.0.attn.wk.weight"].shape[0] // head_dim)
    model = GPT500(vocab=vocab, d=d, n_layer=lay, n_head=n_head, n_kv=n_kv,
                   hidden=hidden, max_seq=max_seq, modern=True, tie=True, rope_theta=theta)
    missing, unexpected = model.load_state_dict(
        {k: v.float() for k, v in sd.items()}, strict=False)
    print(f"加载 {path}: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()
    return model


def load_tokens(profiles: list[str], max_tokens: int, seq: int):
    root = pathlib.Path("/root/autodl-tmp/corpus-v21")
    chunks = []
    total = 0
    for prof in profiles:
        for f in sorted(glob.glob(str(root / prof / "*.bin"))):
            a = np.fromfile(f, dtype=np.uint16).astype(np.int64)
            if a.size < seq:
                continue
            chunks.append(a)
            total += a.size
            print(f"  {pathlib.Path(f).name}: {a.size/1e6:.1f}M tok", flush=True)
            if total >= max_tokens:
                break
        if total >= max_tokens:
            break
    if not chunks:
        raise SystemExit("没有找到可用的 .bin 数据")
    data = np.concatenate(chunks)
    return torch.from_numpy(data)


def window_batch(tokens: torch.Tensor, bs: int, seq: int, gen) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(tokens) - seq - 1
    ix = torch.randint(0, n, (bs,), generator=gen)
    x = torch.stack([tokens[i:i + seq] for i in ix]).cuda()
    y = torch.stack([tokens[i + 1:i + seq + 1] for i in ix]).cuda()
    return x, y


@torch.no_grad()
def eval_loss(model, val: torch.Tensor, bs=2, seq=8192, iters=8, gen=None):
    model.eval()
    tot = 0.0
    for _ in range(iters):
        x, y = window_batch(val, bs, seq, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            tot += float(F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1)))
    model.train()
    return tot / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=200_000_000)
    ap.add_argument("--profiles", default="books_zh,books_v5,wiki_zh,novel")
    ap.add_argument("--seq", type=int, default=8192)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--method", choices=("theta", "pi"), default="theta")
    ap.add_argument("--theta", type=float, default=500_000.0)
    ap.add_argument("--log-every", type=int, default=50)
    a = ap.parse_args()

    theta = a.theta
    if a.method == "pi":
        #: PI：等价于把位置缩小一半；用很小的 theta 达不到，这里直接改 RoPE 表缩放
        theta = 10_000.0
    torch.manual_seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True

    model = load_ckpt(a.init, a.seq, theta).cuda()
    if a.method == "pi":
        head_dim = model.blocks[0].attn.d_head
        pos = torch.arange(a.seq, dtype=torch.float32) / 2.0
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.outer(pos, inv)
        emb = torch.cat([freqs, freqs], dim=-1)
        model.rope_cos.copy_(emb.cos())
        model.rope_sin.copy_(emb.sin())
        print("使用 PI（位置/2）", flush=True)

    tokens = load_tokens(a.profiles.split(","), a.tokens + 2_000_000, a.seq)
    n_val = 2_000_000
    train_tok, val_tok = tokens[:-n_val], tokens[-n_val:]
    steps = math.ceil(a.tokens / (a.bs * a.seq))
    print(f"数据 {len(tokens)/1e6:.1f}M token（val 2M）· 计划 {steps} 步 × {a.bs}×{a.seq}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1,
                            fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup)
        * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    gen = torch.Generator().manual_seed(0)
    t0 = time.time()
    model.train()
    losses = []
    for s in range(1, steps + 1):
        x, y = window_batch(train_tok, a.bs, a.seq, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss))
        if s % a.log_every == 0:
            el = time.time() - t0
            print(f"step {s}/{steps} loss {np.mean(losses[-a.log_every:]):.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} · {s*a.bs*a.seq/el/1e3:.1f}k tok/s "
                  f"· 显存 {torch.cuda.max_memory_allocated()/1e9:.1f}G", flush=True)
    val = eval_loss(model, val_tok, gen=gen)
    print(f"val loss (8k): {val:.4f}", flush=True)

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "meta": {"arch_cfg": {"vocab": int(model.tok_emb.num_embeddings),
                                      "d": int(model.tok_emb.embedding_dim),
                                      "layers": len(model.blocks),
                                      "heads": model.blocks[0].attn.n_head,
                                      "kv_heads": model.blocks[0].attn.n_kv,
                                      "hidden": model.blocks[0].mlp.w1.out_features,
                                      "max_seq": a.seq, "tie": True},
                         "rope_theta": theta, "method": a.method,
                         "ctx_tokens_trained": a.tokens, "val_loss_8k": val}},
               a.out)
    print(f"已存 {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
