# -*- coding: utf-8 -*-
"""MoE 小实验：**稠密 → 稀疏上采样（upcycling）**，单卡 A800 实测。

做什么
-----
1. 先在真实 token 上训一个小的稠密模型（modern 架构、SwiGLU、tied embedding）；
2. 把每个 block 的 MLP **复制成 4 个专家 + 一个 router**（top-2），专家初值 = 原 MLP + 小噪声；
3. 用同样步数继续训：**MoE 腿** vs **稠密对照腿**（同一个起点、同样 token 预算）；
4. 报：总参数 / 激活参数、val loss、吞吐、专家负载是否均衡。

为什么要这个实验（简历向但必须真实）
----------------------------------
· 稠密→MoE 上采样是「已有 1.5B 稠密权重还能不能继续变强」的标准做法；
· 论文里只看总参数没意义，要看 **激活参数不变时 val loss 是否下降**；
· 单卡能跑的最小可信版本：小模型 + 3M token 级预算，趋势能看出来即可。

用法（14655 / A800 80G）：
  python ops/scaling/_moe_upcycle.py --steps 400 --out /root/autodl-tmp/eval/moe_upcycle.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500, MLP  # noqa: E402


# ───────────────────────── MoE 层 ─────────────────────────
class MoEFFN(nn.Module):
    """把 MLP 复制成 n_experts 份，top-k 路由；单卡用 for 循环 + mask，够用。"""

    def __init__(self, base: MLP, d: int, n_experts: int = 4, top_k: int = 2,
                 noise_std: float = 0.005):
        super().__init__()
        assert base.modern, "本实验只做 modern(SwiGLU) 的 MLP"
        self.n_experts, self.top_k = n_experts, top_k
        self.experts = nn.ModuleList()
        for _ in range(n_experts):
            e = MLP(d, base.w1.out_features, modern=True)
            e.load_state_dict({k: v.detach().clone() for k, v in base.state_dict().items()})
            if noise_std > 0:
                with torch.no_grad():
                    for p in e.parameters():
                        p.add_(torch.randn_like(p) * noise_std)
            self.experts.append(e)
        self.router = nn.Linear(d, n_experts, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.aux = torch.zeros((), device="cuda")     #: 负载均衡辅助 loss（训练循环读取）
        self.usage = torch.zeros(n_experts)           #: 累计路由计数（监控用）

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)
        topv, topi = probs.topk(self.top_k, dim=-1)
        topv = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        out = torch.zeros_like(flat)
        for e in range(self.n_experts):
            mask = (topi == e)                      #: (N, k)
            if not bool(mask.any()):
                continue
            w = (topv * mask).sum(dim=-1, keepdim=True)        #: (N, 1)
            idx = mask.any(dim=-1).nonzero(as_tuple=True)[0]
            y = self.experts[e](flat[idx])
            out.index_add_(0, idx, y * w[idx])
        #: Switch-Transformer 式负载均衡：专家被选中的比例要均匀
        frac = torch.stack([(topi == e).float().mean() for e in range(self.n_experts)])
        self.aux = self.n_experts * (frac * probs.mean(dim=0)).sum() * 0.5
        self.usage += frac.detach().cpu()
        return out.view(B, T, D)


def moe_ify(model: GPT500, n_experts: int = 4, top_k: int = 2) -> int:
    d = model.tok_emb.embedding_dim
    for blk in model.blocks:
        blk.mlp = MoEFFN(blk.mlp, d, n_experts, top_k).cuda()
    return n_experts


# ───────────────────────── 数据 & 训练 ─────────────────────────
def load_tokens(path: str, val_path: str | None = None):
    a = np.fromfile(path, dtype=np.uint16).astype(np.int64)
    t = torch.from_numpy(a)
    if val_path:
        v = np.fromfile(val_path, dtype=np.uint16).astype(np.int64)
        return t, torch.from_numpy(v)
    n_val = 1_000_000
    return t[:-n_val], t[-n_val:]


def batch(tokens: torch.Tensor, bs: int, seq: int, gen=None):
    ix = torch.randint(0, len(tokens) - seq - 1, (bs,), generator=gen)
    x = torch.stack([tokens[i:i + seq] for i in ix]).cuda()
    y = torch.stack([tokens[i + 1:i + seq + 1] for i in ix]).cuda()
    return x, y


@torch.no_grad()
def eval_loss(model, val, bs=8, seq=1024, iters=20, gen=None):
    model.eval()
    tot = 0.0
    for _ in range(iters):
        x, y = batch(val, bs, seq, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
        tot += float(loss)
    model.train()
    return tot / iters


def train(model, tokens, steps: int, lr: float, tag: str, bs=8, seq=1024,
          aux_w: float = 0.01, log_every=100):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    gen = torch.Generator().manual_seed(0)
    model.train()
    losses = []
    t0 = time.time()
    for s in range(1, steps + 1):
        x, y = batch(tokens, bs, seq, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
            if aux_w > 0:
                aux = sum(float(aux_w) * blk.mlp.aux for blk in model.blocks
                          if hasattr(blk.mlp, "aux"))
                loss = loss + aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss))
        if s % log_every == 0:
            el = time.time() - t0
            print(f"[{tag}] step {s}/{steps} loss {np.mean(losses[-log_every:]):.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} · {s*bs*seq/el/1e3:.1f}k tok/s", flush=True)
    return {"tag": tag, "loss_last100": float(np.mean(losses[-100:])),
            "tok_per_s": round(steps * bs * seq / (time.time() - t0)), "steps": steps}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="/root/autodl-tmp/wt103_train.bin")
    ap.add_argument("--val", default=None)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out", default="/root/autodl-tmp/eval/moe_upcycle.json")
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--topk", type=int, default=2)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True

    cfg = dict(vocab=65536, d=768, n_layer=12, n_head=12, n_kv=4, hidden=2048,
               max_seq=1024, modern=True, tie=True)
    train_tok, val_tok = load_tokens(a.tokens, a.val)
    print(f"tokens: train {len(train_tok)/1e6:.1f}M / val {len(val_tok)/1e6:.1f}M", flush=True)

    # 1) 稠密起点：从零训 steps 步
    dense = GPT500(**cfg).cuda()
    total_dense = sum(p.numel() for p in dense.parameters())
    print(f"稠密模型 {total_dense/1e6:.1f}M 参数", flush=True)
    r = {}
    r["dense_train"] = train(dense, train_tok, a.steps, 6e-4, "dense")
    r["dense_val_after"] = eval_loss(dense, val_tok)
    print(f"稠密起点 val loss: {r['dense_val_after']:.4f}", flush=True)
    torch.save({"model": dense.state_dict(),
                "cfg": cfg, "tag": "dense_moe_demo"},
               "/root/autodl-tmp/moe_dense_small.pt")

    # 2) 稠密对照腿：继续训 steps 步
    dense2 = GPT500(**cfg).cuda()
    dense2.load_state_dict(dense.state_dict())
    r["dense_cont_train"] = train(dense2, train_tok, a.steps, 3e-4, "dense-cont")
    r["dense_val_cont"] = eval_loss(dense2, val_tok)
    print(f"稠密对照 val loss: {r['dense_val_cont']:.4f}", flush=True)

    # 3) MoE 上采样腿：复制专家 + router，继续同样步数
    moe = GPT500(**cfg).cuda()
    moe.load_state_dict(dense.state_dict())
    n_exp = moe_ify(moe, a.experts, a.topk)
    total_moe = sum(p.numel() for p in moe.parameters())
    # 激活参数：注意力/嵌入/头 全算 + 每层只用 top_k/n_exp 份专家
    experts = sum(p.numel() for blk in moe.blocks for p in blk.mlp.experts.parameters())
    non_expert = total_moe - experts
    active = non_expert + experts * a.topk / a.experts
    r["moe_val_start"] = eval_loss(moe, val_tok)          #: 上采样后、未训练
    print(f"MoE 上采样后（未训练）val loss: {r['moe_val_start']:.4f}", flush=True)
    r["moe_train"] = train(moe, train_tok, a.steps, 3e-4, "moe")
    r["moe_val_after"] = eval_loss(moe, val_tok)
    r["params"] = {"dense_total": total_dense, "moe_total": total_moe,
                   "moe_active": active, "n_experts": n_exp, "top_k": a.topk}
    usage = [blk.mlp.usage.tolist() for blk in moe.blocks]
    frac = torch.tensor(usage).mean(dim=0)
    frac = (frac / frac.sum()).tolist()
    r["expert_usage_mean"] = [round(f, 3) for f in frac]
    print(f"MoE val loss: {r['moe_val_after']:.4f} | 参数 {total_moe/1e6:.1f}M "
          f"(激活 {active/1e6:.1f}M) | 专家负载 {[round(f,2) for f in frac]}", flush=True)

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
