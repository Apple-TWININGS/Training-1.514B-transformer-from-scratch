#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""500M（legacy M500L）稠密 → 玩具 MoE 稀疏上采样实验（单卡 A800 80G 可跑）。

背景
----
- 2026-11-25 的 `_moe_upcycle.py` 是 125.8M、WT103、从零训 400 步的玩具：
  top-2（4 专家）val loss -0.040 nats，但激活参数 1.45×；top-1（激活≈稠密）只 -0.007。
  结论：收益≈多算，不是结构魔法。
- 本脚本把同一问题搬到**真实的 500M 稠密权重**上（M500L，legacy：d=1280 / 26 层 / GQA 16-4 /
  GELU / wpe / untied / 65k），用真实 65k 语料（CPT v2 pilot mix）继续训练，三臂同数据、同步数、同 lr。
  **起点用 S16**（`500MS16/M500L_S16.pt`；用户确认 S9Lite~S17 才是正常权重；M500L pretrain base 可能已坏，勿用）：
    * dense : 原稠密继续训（对照）
    * top1  : 每个 block 的 MLP 复制成 4 个专家，top-1 路由（激活≈稠密 509.7M）
    * top2  : 同 4 专家，top-2 路由（激活≈740M，总参≈1.20B）
  目的：看 500M 上「upcycle 收益 vs 额外激活算力」是否仍是 125M 玩具的规律。

为什么 500M 合适
----------------
- 4 专家 upcycle 后总参约 1.20B：AdamW fp32 状态 + 激活在 80GB 卡上放得下（单卡可跑）。
- 1.5B 上采样到 ~4.5B：优化器状态单卡放不下（需要 ZeRO/FSDP/多卡）。
- 500M 的 tokenizer 就是 65k（md5 d35c190f...，与 cpt_v20 mix 完全一致），可以直接吃 CPT v2 语料。

用法（有卡时；002 现在被 CPT v2 pilot 占着，等它结束或换一张卡）
--------------------------------------------------------------
  cd /root/repo
  nohup /root/miniconda3/bin/python ops/scaling/_moe_upcycle_500m.py \
      --ckpt /root/autodl-tmp/500MS16/M500L_S16.pt \
      --tokens 50e6 --arms dense,top1,top2 \
      --out /root/autodl-tmp/moe_500m_toy/results.json \
      > /root/_moe_500m_toy.log 2>&1 &

  # CPU 小冒烟（随机 tiny 模型，不读 ckpt/语料）：
  /root/miniconda3/bin/python ops/scaling/_moe_upcycle_500m.py --tiny --steps 2 --out /tmp/moe500_tiny.json

数据与评测
----------
- 训练：`V2Sampler` 读 `cpt_v20_1b_pilot_mix/manifest.json`（15 profiles、sample_weight 权重、随机窗口）。
  每臂新建同 seed 的 sampler ⇒ 三臂看到完全相同的 token 流。
- 验证：`cpt800m_clean/wiki` 尾部固定 1M token（**不在** pilot mix 里，避免泄漏；
  它和 mix 里的 old_wiki 来源不同，仅作中文 wiki 域的代理）。
- 记录：起始/结束 val loss、吞吐、总参/激活参、每层专家使用率、gate 质量、专家两两权重余弦。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = pathlib.Path(os.environ.get("REPO_ROOT", "/root/repo"))
sys.path.insert(0, str(REPO))
from research.pretrain500 import GPT500, MLP  # noqa: E402

DEFAULT_CKPT = "/root/autodl-tmp/500MS16/M500L_S16.pt"
DEFAULT_CORP = "/root/autodl-tmp/corpus-knowledge-cpt/cpt_v20_1b_pilot_mix"
DEFAULT_VAL = "/root/autodl-tmp/corpus-knowledge-cpt/cpt800m_clean/wiki/clean__part-000.bin"


# ───────────────────────── MoE 层（legacy GELU + modern SwiGLU 都支持） ─────────────────────────
class MoEFFN(nn.Module):
    """把 dense MLP 复制成 n_experts 份 + 一个 router；top-k 路由；Switch 式负载均衡 aux。"""

    def __init__(self, base: MLP, d: int, n_experts: int = 4, top_k: int = 2,
                 noise_std: float = 0.005):
        super().__init__()
        assert isinstance(base, MLP), type(base)
        self.n_experts, self.top_k = n_experts, top_k
        self.modern = base.modern
        hidden = base.w1.out_features if base.modern else base.fc.out_features
        self.experts = nn.ModuleList()
        # base MLP 在 GPU 上；新建专家/路由必须跟到同一个 device（否则 CPU 上 matmul 报错；
        # CPU tiny 冒烟发现不了，2026-12-31 在 15553 的 top1 臂实际踩到）。
        _dev = next(base.parameters()).device
        for _ in range(n_experts):
            e = MLP(d, hidden, modern=base.modern).to(_dev)
            e.load_state_dict({k: v.detach().clone() for k, v in base.state_dict().items()})
            if noise_std > 0:
                with torch.no_grad():
                    for p in e.parameters():
                        p.add_(torch.randn_like(p) * noise_std)
            self.experts.append(e)
        self.router = nn.Linear(d, n_experts, bias=False).to(_dev)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        # 训练期累计统计（只用于报告）
        self.aux = None
        self.usage = None          # 每专家被 top-k 选中的平均比例
        self.gate_mass = None      # 每专家平均 gate 概率（softmax 后）
        self.seen = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)
        topv, topi = probs.topk(self.top_k, dim=-1)
        topv = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        out = torch.zeros_like(flat)
        for e in range(self.n_experts):
            mask = (topi == e)
            if not bool(mask.any()):
                continue
            idx = mask.any(dim=-1).nonzero(as_tuple=True)[0]
            w = (topv * mask).sum(dim=-1, keepdim=True)[idx]
            y = self.experts[e](flat[idx])
            out.index_add_(0, idx, y * w)
        frac = torch.stack([(topi == e).float().mean() for e in range(self.n_experts)])
        # Switch-Transformer aux：n * sum(frac * mean_probs)，乘 0.5 是常见写法
        self.aux = self.n_experts * (frac * probs.mean(dim=0)).sum() * 0.5
        if self.training:
            det = frac.detach().cpu()
            self.usage = det if self.usage is None else self.usage + det
            gm = probs.mean(dim=0).detach().cpu()
            self.gate_mass = gm if self.gate_mass is None else self.gate_mass + gm
            self.seen += 1
        return out.view(B, T, D)


def moe_ify(model: GPT500, n_experts: int, top_k: int, noise_std: float, seed: int = 0) -> int:
    d = model.tok_emb.embedding_dim
    # 用全局 RNG 状态做噪声：固定 seed，让 top1/top2 两臂从完全相同的专家初值出发
    torch.manual_seed(seed)
    for blk in model.blocks:
        blk.mlp = MoEFFN(blk.mlp, d, n_experts, top_k, noise_std)
    return n_experts


# ───────────────────────── 模型加载（500M legacy） ─────────────────────────
def build_500m(ckpt_path: str, device: torch.device, tiny: bool = False) -> GPT500:
    if tiny:
        return GPT500(vocab=256, d=64, n_layer=2, n_head=4, n_kv=2, hidden=128,
                      max_seq=64, modern=False, tie=False).to(device)
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = blob.get("meta") or {}
    arch = meta.get("arch_cfg") or {}
    if not arch:
        # M500L.latest.pt 只有 {model, head, step, done}；按 done.json 的 legacy 结构
        arch = dict(d=1280, layers=26, heads=16, kv_heads=4, hidden=3456, tie=False)
    modern = str(meta.get("arch", arch.get("arch", "legacy"))).lower() == "modern"
    model = GPT500(vocab=int(arch.get("vocab", 65536)), d=int(arch["d"]),
                   n_layer=int(arch["layers"]), n_head=int(arch["heads"]),
                   n_kv=int(arch["kv_heads"]), hidden=int(arch["hidden"]),
                   max_seq=4096, modern=modern, tie=bool(arch.get("tie", False)))
    missing, unexpected = model.load_state_dict(blob["model"], strict=False)
    if missing or unexpected:
        raise SystemExit(f"state_dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.to(device)


def param_counts(model: GPT500) -> dict:
    total = sum(p.numel() for p in model.parameters())
    experts = 0
    e = k = 0
    for blk in model.blocks:
        m = blk.mlp
        if hasattr(m, "experts"):
            experts += sum(p.numel() for p in m.experts.parameters())
            e, k = m.n_experts, m.top_k
    non = total - experts
    active = non + (experts * k / e if e else 0)
    return {"total": total, "active": int(active), "non_expert": non,
            "expert_params": experts, "n_experts": e, "top_k": k}


# ───────────────────────── 数据 ─────────────────────────
class TinySampler:
    def __init__(self, vocab: int, seed: int = 1234):
        self.vocab = vocab
        self.rng = np.random.RandomState(seed)

    def next_tokens(self, need: int):
        return self.rng.randint(1, self.vocab, size=need + 1, dtype=np.uint16)


def make_sampler(args):
    if args.tiny:
        return TinySampler(256, seed=args.seed)
    from ops.train._v2_sampler import V2Sampler
    return V2Sampler(args.corp, seed=args.seed)


def load_val(args):
    if args.tiny:
        rng = np.random.RandomState(7)
        return rng.randint(1, 256, size=4096, dtype=np.int64).astype(np.int64)
    a = np.memmap(args.val_file, dtype=np.uint16, mode="r")
    n = min(int(args.val_tokens), int(a.size))
    start = int(a.size) - n  # 取尾部，固定窗口
    return np.asarray(a[start:start + n], dtype=np.int64)


@torch.no_grad()
def eval_loss(model, val, bs: int, seq: int, device: torch.device, autocast, max_batches: int = 0):
    model.eval()
    stride = bs * seq
    starts = list(range(0, len(val) - 1 - stride + 1, stride))
    if max_batches:
        starts = starts[:max_batches]
    tot = 0.0
    cnt = 0
    for s in starts:
        x = torch.from_numpy(val[s:s + stride]).reshape(bs, seq).to(device)
        y = torch.from_numpy(val[s + 1:s + 1 + stride]).reshape(bs, seq).to(device)
        with autocast:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1),
                                   reduction="sum")
        tot += float(loss)
        cnt += int(y.numel())
    model.train()
    return tot / max(1, cnt)


# ───────────────────────── 训练 ─────────────────────────
def train_arm(arm, model, sampler, args, device, autocast, log):
    steps = int(args.steps) if args.steps else int(args.tokens // (args.batch * args.seq))
    if steps <= 0:
        raise SystemExit("steps <= 0")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    def lr_at(s):
        if s <= args.warmup:
            return args.lr * s / max(1, args.warmup)
        frac = (s - args.warmup) / max(1, steps - args.warmup)
        return args.lr * (args.lr_floor + (1 - args.lr_floor) * 0.5 * (1 + math.cos(math.pi * frac)))

    model.train()
    t0 = time.time()
    hist = []
    total = steps * args.batch * args.seq
    for s in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        buf = sampler.next_tokens(args.batch * args.seq)
        x = torch.from_numpy(buf[:-1].astype(np.int64)).reshape(args.batch, args.seq).to(device)
        y = torch.from_numpy(buf[1:].astype(np.int64)).reshape(args.batch, args.seq).to(device)
        with autocast:
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
            aux = None
            if arm != "dense" and args.aux > 0:
                aux = sum(args.aux * blk.mlp.aux for blk in model.blocks
                          if getattr(blk.mlp, "aux", None) is not None)
                loss = loss + aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if s % args.log_every == 0 or s == steps:
            el = max(time.time() - t0, 1e-9)
            rec = {"step": s, "tokens": s * args.batch * args.seq,
                   "loss": round(float(loss), 4),
                   "aux": round(float(aux), 4) if aux is not None else None,
                   "lr": round(lr_at(s), 8), "tok_s": round(s * args.batch * args.seq / el)}
            hist.append(rec)
            log(rec)
    return {"steps": steps, "tokens": total, "sec": round(time.time() - t0, 1),
            "tok_s": round(total / max(time.time() - t0, 1e-9)), "history": hist}


def moe_diagnostics(model: GPT500) -> list:
    out = []
    for i, blk in enumerate(model.blocks):
        m = blk.mlp
        if not hasattr(m, "experts"):
            continue
        usage = (m.usage / max(1, m.seen)).tolist() if m.usage is not None else None
        gate = (m.gate_mass / max(1, m.seen)).tolist() if m.gate_mass is not None else None
        vecs = []
        for e in m.experts:
            vecs.append(torch.cat([p.detach().reshape(-1).float() for p in e.parameters()]))
        V = torch.stack(vecs)
        Vn = V / V.norm(dim=1, keepdim=True).clamp_min(1e-9)
        cos = Vn @ Vn.T
        off = cos[~torch.eye(len(vecs), dtype=torch.bool, device=cos.device)]
        out.append({"layer": i, "usage": [round(u, 3) for u in usage] if usage else None,
                    "gate": [round(g, 3) for g in gate] if gate else None,
                    "mean_pairwise_cos": round(float(off.mean()), 4)})
    return out


def summarize_moe(diag: list) -> dict:
    if not diag:
        return {}
    n = len(diag)
    usage0 = [l["usage"] for l in diag if l["usage"]]
    gate0 = [l["gate"] for l in diag if l["gate"]]
    out = {"layers": n,
           "expert_usage_mean_over_layers": [round(float(np.mean([u[j] for u in usage0])), 3)
                                              for j in range(len(usage0[0]))],
           "expert_gate_mean_over_layers": [round(float(np.mean([g[j] for g in gate0])), 3)
                                             for j in range(len(gate0[0]))],
           "expert_cos_mean_over_layers": round(float(np.mean([l["mean_pairwise_cos"] for l in diag])), 4),
           "expert_cos_min_max": [min(l["mean_pairwise_cos"] for l in diag),
                                  max(l["mean_pairwise_cos"] for l in diag)]}
    return out


# ───────────────────────── main ─────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--corp", default=DEFAULT_CORP)
    ap.add_argument("--val-file", default=DEFAULT_VAL)
    ap.add_argument("--val-tokens", type=int, default=1_048_576)
    ap.add_argument("--arms", default="dense,top1,top2")
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--tokens", type=float, default=50e6, help="每臂继续训练的 token 数")
    ap.add_argument("--steps", type=int, default=0, help=">0 时覆盖 --tokens 算出的步数")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lr-floor", type=float, default=0.1)
    ap.add_argument("--aux", type=float, default=0.01)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--val2-file", default="", help="可选：第二个 in-distribution val（主 val 仍为 --val-file）")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="/root/autodl-tmp/moe_500m_toy/results.json")
    ap.add_argument("--save-dir", default="/root/autodl-tmp/moe_500m_toy/ckpts")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--max-eval-batches", type=int, default=0)
    ap.add_argument("--tiny", action="store_true", help="CPU 冒烟：随机 tiny 模型 + 随机 token")
    a = ap.parse_args()

    if a.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(a.device)
    autocast = (contextlib.nullcontext() if device.type == "cpu"
                else torch.autocast("cuda", dtype=torch.bfloat16))
    print(f"[moe500] device={device} arms={a.arms} experts={a.experts} tokens/arm={a.tokens/1e6:.0f}M "
          f"batch={a.batch} seq={a.seq} lr={a.lr} aux={a.aux} tiny={a.tiny}", flush=True)

    val = load_val(a)
    val2 = None
    if a.val2_file:
        _a2 = argparse.Namespace(**vars(a)); _a2.val_file = a.val2_file
        val2 = load_val(_a2)
        print(f"[moe500] val2 (in-dist) = {a.val2_file} tokens={len(val2):,}", flush=True)
    def log(rec):
        print(f"  [{rec['step']:>6}] loss {rec['loss']:.4f} aux {rec['aux']} lr {rec['lr']:.2e} "
              f"{rec['tok_s']:,} tok/s", flush=True)

    out_dir = pathlib.Path(a.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    save_dir = pathlib.Path(a.save_dir)
    if not a.no_save:
        save_dir.mkdir(parents=True, exist_ok=True)
    result = {"cfg": {k: v for k, v in vars(a).items()}, "device": str(device), "arms": {}}
    torch.manual_seed(a.seed)

    def fresh_model(arm):
        m = build_500m(a.ckpt, device, tiny=a.tiny)
        if arm != "dense":
            top_k = 1 if arm == "top1" else 2
            moe_ify(m, a.experts, top_k, a.noise, seed=a.seed)
        m.train()
        return m

    # 起始 val loss：任意臂都从同一 dense 权重开始，先量一次
    m0 = fresh_model("dense")
    start_val = eval_loss(m0, val, a.batch, a.seq, device, autocast, a.max_eval_batches)
    result["start_val"] = start_val
    print(f"[moe500] dense start val loss = {start_val:.4f}", flush=True)
    start_val2 = None
    if val2 is not None:
        start_val2 = eval_loss(m0, val2, a.batch, a.seq, device, autocast, a.max_eval_batches)
        result["start_val2"] = start_val2
        print(f"[moe500] dense start val2 (in-dist) loss = {start_val2:.4f}", flush=True)
    del m0
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        print(f"===== arm {arm} =====", flush=True)
        model = fresh_model(arm)
        pc = param_counts(model)
        sampler = make_sampler(a)
        t_arm = time.time()
        rec = {"params": pc, "start_val": start_val, "start_val2": start_val2}
        if arm != "dense":
            rec["val_after_upsample_before_train"] = eval_loss(
                model, val, a.batch, a.seq, device, autocast, a.max_eval_batches)
            print(f"[moe500] {arm} val before training = {rec['val_after_upsample_before_train']:.4f}", flush=True)
            if val2 is not None:
                rec["val2_after_upsample_before_train"] = eval_loss(
                    model, val2, a.batch, a.seq, device, autocast, a.max_eval_batches)
                print(f"[moe500] {arm} val2 before training = {rec['val2_after_upsample_before_train']:.4f}", flush=True)
        rec["train"] = train_arm(arm, model, sampler, a, device, autocast, log)
        rec["val_after"] = eval_loss(model, val, a.batch, a.seq, device, autocast, a.max_eval_batches)
        if val2 is not None:
            rec["val2_after"] = eval_loss(model, val2, a.batch, a.seq, device, autocast, a.max_eval_batches)
        if arm != "dense":
            rec["moe"] = summarize_moe(moe_diagnostics(model))
            print(f"[moe500] {arm} usage={rec['moe'].get('expert_usage_mean_over_layers')} "
                  f"gate={rec['moe'].get('expert_gate_mean_over_layers')} "
                  f"cos={rec['moe'].get('expert_cos_mean_over_layers')}", flush=True)
        rec["wall_sec"] = round(time.time() - t_arm, 1)
        if not a.no_save:
            ck = save_dir / f"moe500_{arm}.pt"
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "arm": arm, "params": pc, "val_after": rec["val_after"]}, ck)
            rec["ckpt"] = str(ck)
            print(f"[moe500] saved {ck} ({ck.stat().st_size/1e9:.2f} GB)", flush=True)
        result["arms"][arm] = rec
        pathlib.Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n",
                                       encoding="utf-8")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("=== summary ===", flush=True)
    for arm, rec in result["arms"].items():
        p = rec["params"]
        extra = ""
        if rec.get("start_val2") is not None:
            extra = f" | val2 {rec['start_val2']:.4f} -> {rec['val2_after']:.4f} (delta {rec['val2_after']-rec['start_val2']:+.4f})"
        print(f"{arm:6s} total={p['total']/1e6:.1f}M active={p['active']/1e6:.1f}M "
              f"val {rec['start_val']:.4f} -> {rec['val_after']:.4f} "
              f"(delta {rec['val_after']-rec['start_val']:+.4f}){extra} tok/s {rec['train']['tok_s']:,}", flush=True)
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
