#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MLP + LoRA-attention SFT expert from a shared backbone.

Start from the SFT-10.2 backbone, freeze embedding / RMSNorm / QK-norm and the
attention base weights, train the SwiGLU MLP matrices plus low-rank adapters
(LoRA) on the attention projections (`wq/wk/wv/wo` of every layer).  The saved
checkpoint is a normal full model-only `.pt` (fp32 state_dict + meta) **with the
LoRA deltas merged into the attention weights**, so existing evaluators can
load it like any other arm.  A separate `<out>.lora.pt` keeps the adapters.

Derived from `_sft_mlp_only.py` with the same data pipeline / packing /
no-replacement sampler / schedule, plus:

* LoRA rank r (default 8) on wq/wk/wv/wo of all 28 layers (B initialised to 0 so
  the model starts exactly at the base checkpoint);
* MLP full-trainable, LoRA on its own LR (`--lora-lr`, default 1e-4);
* parameter-count assertions for MLP and LoRA tensors;
* scope / init / lora config / final loss recorded in `meta`.

The model is read the same way as the original: architecture is reconstructed
from the checkpoint (`top-level arch` / `meta.arch_cfg` / weight shapes), which
matters for the 1.5B modern GPT500 (QK-norm, GQA, tied embeddings).

Only answer tokens contribute to the loss: the prompt is masked with -100.

Usage
-----
    python ops/train/_sft_lora_attn.py \
        --init <CKPT_DIR>/ckpt_sft_v102_full.pt \
        --sft <CKPT_DIR>/quality_new_experts/reasoning_vertical_mix_v23b.jsonl \
        --tok <CKPT_DIR>/tokenizer65k/tokenizer.json \
        --out <CKPT_DIR>/experts_v23/reasoning_lora_attn.pt \
        --steps 1500 --batch 1 --seq 4096 --pack 1 --no-replacement \
        --lr 2e-6 --warmup 50 --lora-r 8 --lora-alpha 16 --lora-lr 1e-4
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from research.pretrain500 import GPT500  # noqa: E402

EOS = 1

#: exactly the trainable tensors of the MLP-only experts
MLP_PARAM_RE = re.compile(r"blocks\.\d+\.mlp\.(?:w1|w2|w3)\.weight$")


class LoRALinear(nn.Module):
    """y = base(x) + scale * (x @ A^T @ B^T), B initialised to zeros."""

    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = float(alpha) / float(r)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


def lora_modules(model):
    return {name: mod for name, mod in model.named_modules() if isinstance(mod, LoRALinear)}


def export_merged_state(model):
    """Merge LoRA into the base attention weights, restoring standard keys."""
    mods = lora_modules(model)
    out = {}
    for k, v in model.state_dict().items():
        if ".lora_A" in k or ".lora_B" in k:
            continue
        if k.endswith(".base.weight"):
            parent = k[: -len(".base.weight")]
            m = mods[parent]
            out[parent + ".weight"] = (
                m.base.weight.detach().float()
                + (m.lora_B.detach().float() @ m.lora_A.detach().float()) * m.scale
            )
        else:
            out[k] = v
    return out


def lora_state(model):
    return {
        name: {
            "A": m.lora_A.detach().cpu(),
            "B": m.lora_B.detach().cpu(),
            "scale": m.scale,
        }
        for name, m in lora_modules(model).items()
    }


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_from_ckpt(path: pathlib.Path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    meta = ck.get("meta") or {}
    cfg = dict(meta.get("arch_cfg") or {})
    #: 2026-11-16：1.5B 的 ckpt 是 **compile + DDP** 存下来的，键带前缀
    #: （`module._orig_mod.blocks.0...`）。不剥前缀，下面的「按权重形状反推架构」
    #: 全部落空 → KeyError: 'vocab'（冒烟第一次就撞上）。
    _m = ck["model"]
    _pref = ("module._orig_mod.", "module.", "_orig_mod.")
    if any(str(k).startswith(_pref) for k in _m):
        _m = {str(k): v for k, v in _m.items()}
        for _p in _pref:
            if any(k.startswith(_p) for k in _m):
                _m = {k[len(_p):] if k.startswith(_p) else k: v for k, v in _m.items()}
        log("已剥掉权重键前缀（compile/DDP）")
    #: 顶层 vocab / arch 作为兜底（1.5B 的 ckpt 就是这么存的）
    if "vocab" in ck and "vocab" not in cfg:
        cfg["vocab"] = int(ck["vocab"])
    if isinstance(ck.get("arch"), dict):
        #: 1.5B 的 ckpt 把完整架构放在顶层 arch 里（d/layers/heads/kv_heads/hidden/vocab）
        #: 顶层 arch 是**权威**：meta.arch_cfg 是 compile 时代写的，heads 可能是 36
        #: （d//64 推出来的），会让 q_norm 形状从 144 变成 64。
        for _k, _v in ck["arch"].items():
            cfg[_k] = _v
        #: 训练器用的是 n_layer / n_head / n_kv，SFT 这边用 layers / heads / kv_heads
        #: —— 不映射的话下面「反推」会把 heads 推成 d//64=36、q_norm 变成 64（撞过两次）
        for _a, _b in (("n_head", "heads"), ("n_kv", "kv_heads"), ("n_layer", "layers")):
            if _a in ck["arch"]:
                cfg[_b] = int(ck["arch"][_a])
        log(f"顶层 arch 已并入: {sorted(ck['arch'])}")
    elif ck.get("arch") and "arch" not in cfg:
        cfg["arch"] = str(ck["arch"])
    m = _m
    #: ⚠️ M500L.latest.pt 这类「从没做过 SFT」的基座**没有 meta**（`meta` 为 None），
    #: 只用 meta 会退回 d=1024 的默认值 → `size mismatch`（2026-10-31 03:12 实测）。
    #: 所以这里**从权重形状反推**架构，meta 只作为补充。
    tok = m.get("tok_emb.weight")
    if tok is not None and tok.dim() == 2:
        cfg["vocab"] = int(tok.shape[0])
        cfg["d"] = int(tok.shape[1])
    wpe = m.get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else int(cfg.get("max_seq") or 2048)
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    if layers:
        cfg["layers"] = layers
    wq = m.get("blocks.0.attn.wq.weight")
    wk = m.get("blocks.0.attn.wk.weight")
    if wq is not None and wk is not None:
        d = int(wq.shape[0])
        kv_dim = int(wk.shape[0])
        if "heads" not in cfg or "kv_heads" not in cfg:
            n_head = int(cfg.get("heads") or d // 64)
            cfg.setdefault("heads", n_head)
            cfg.setdefault("kv_heads", max(1, int(round(n_head * kv_dim / max(wq.shape[1], 1)))))
    if "hidden" not in cfg:
        for _k in ("blocks.0.mlp.fc.weight", "blocks.0.mlp.fc1.weight",
                   "blocks.0.mlp.w1.weight", "blocks.0.mlp.up.weight"):
            _t = m.get(_k)
            if _t is not None and _t.dim() == 2:
                cfg["hidden"] = int(_t.shape[0])
                break
    if wpe is None:
        cfg["arch"] = "modern"
    elif not cfg.get("arch"):
        cfg["arch"] = "legacy"
    #: 2026-11-16：1.5B 的 checkpoint 是 **tied** 存的（state_dict 里 head.weight 与
    #: tok_emb.weight 是同一份张量）。只看 meta 会默认 tie=False → 模型变成 1.66B
    #: （多出 151M 的独立 lm_head），与训练时的 1.51B 不是同一个架构。
    if "tie" not in cfg:
        _te, _hd = m.get("tok_emb.weight"), m.get("head.weight")
        if _te is not None and _hd is not None and _te.shape == _hd.shape:
            cfg["tie"] = bool(torch.equal(_te.float(), _hd.float()))
            log(f"tie 由权重推断: {cfg['tie']}")
        else:
            cfg["tie"] = False
    log(f"架构（从权重反推）: {cfg}")
    model = GPT500(
        vocab=int(cfg["vocab"]),
        d=int(cfg["d"]),
        n_layer=int(cfg["layers"]),
        n_head=int(cfg["heads"]),
        n_kv=int(cfg["kv_heads"]),
        hidden=int(cfg["hidden"]),
        max_seq=max(max_seq, 2048),
        modern=str(cfg.get("arch")) == "modern",
        tie=bool(cfg.get("tie", False)),
    )
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    head = ck.get("head")
    #: ⚠️ M500L_base.pt 里 `head` 是一个**字符串**（tied 标记），不是 dict；
    #: 直接 dict 解包会 `'str' object has no attribute 'float'`（2026-10-31 03:10 实测）。
    if isinstance(head, dict):
        sd.update({k: v.float() for k, v in head.items() if torch.is_tensor(v)})
    elif head is not None:
        log(f"head 不是 dict 而是 {type(head).__name__}，按 untied 处理（跳过）")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    log(f"装权重：缺失 {len(missing)} · 多余 {len(unexpected)}")
    if missing:
        log(f"  缺失示例 {missing[:4]}")
    return model, cfg


def _parse_mix(mix: str) -> dict:
    """`--mix '{"code*": 3.0, "cot_math": 1.5, "default": 1.0}'` → 归一化成查表用的 dict。

    为什么要有这层：SFT 的「代码份额 ×3」原来靠**复制行**实现（代码版 391,821 行里
    32,890 行是完全重复的对）。2026-11-10 定的是方案 A：数据只留唯一一份，
    份额交给采样权重。支持三种键：
      · 精确 tag 名        `cot_math`
      · 前缀 + `*`         `code*`（匹配 code / code_impl / code_ml / …）
      · `default`          没命中的兜底（默认 1.0）
    """
    if not mix.strip():
        return {}
    raw = json.loads(mix)
    out = {}
    for k, v in raw.items():
        out[str(k)] = float(v)
    return out


def row_weight(tag: str, mix: dict) -> float:
    """一条样本的采样权重：精确名 > 前缀（按最长前缀）> default > 1.0。"""
    if not mix:
        return 1.0
    tag = str(tag or "")
    if tag in mix:
        return max(0.0, mix[tag])
    best = None
    for k in mix:
        if k.endswith("*") and tag.startswith(k[:-1]):
            if best is None or len(k) > len(best):
                best = k
    if best is not None:
        return max(0.0, mix[best])
    return max(0.0, mix.get("default", 1.0))


def make_batches(rows: list[dict], tok, bs: int, seq: int, steps: int, seed: int = 0,
                 mix: dict | None = None, pack: bool = False,
                 no_replacement: bool = False, token_mix: bool = False):
    g = torch.Generator().manual_seed(seed)
    encoded, tags = [], []
    for r in rows:
        q = tok.encode(str(r["prompt"])).ids
        a = tok.encode(str(r["answer"])).ids + [EOS]
        if len(a) < 2:
            continue
        ids = (q + a)[:seq + 1]
        lab = ([-100] * min(len(q), seq) + a)[:len(ids)]
        if len(ids) < 16:
            continue
        encoded.append((torch.tensor(ids), torch.tensor(lab)))
        tags.append(str(r.get("tag") or ""))
    log(f"可用样本 {len(encoded):,} / {len(rows):,}")

    w = torch.tensor([row_weight(t, mix or {}) for t in tags], dtype=torch.float64)
    probs = None
    if mix and float(w.sum()) > 0:
        if token_mix:
            lens = torch.tensor([max(1, int((l != -100).sum())) for _, l in encoded], dtype=torch.float64)
            probs = w / lens
            # zero-weight tags stay out; avoid multinomial with exact zeros
            probs = probs / probs.sum()
            log("采样权重模式：token-mix（按期望 token 份额；w / token 数）")
        else:
            probs = w / w.sum()
            log("采样权重模式：row-mix（旧语义，按行）")
    # What the *data* actually contains.  This is the number that matters for a full epoch.
    tok_sum = {}
    for t, (_, l) in zip(tags, encoded):
        tok_sum[t] = tok_sum.get(t, 0) + int((l != -100).sum())
    tt = sum(tok_sum.values())
    top = sorted(tok_sum.items(), key=lambda kv: -kv[1])[:8]
    log("实际答案 token 份额（优化目标，数据）: " + " · ".join(f"{k} {v/max(1,tt):.1%}" for k, v in top))

    # No-replacement epoch iterator.  Weighted sampling without replacement is
    # used only to decide *order*: a full epoch still visits every row once,
    # so an epoch's actual token share equals the dataset token share above.
    order, pos = [], 0
    def next_index():
        nonlocal order, pos
        if pos >= len(order):
            if probs is None:
                order = torch.randperm(len(encoded), generator=g).tolist()
            else:
                valid = torch.nonzero(probs > 0, as_tuple=False).flatten()
                p = probs[valid]
                sel = torch.multinomial(p, len(valid), replacement=False, generator=g)
                order = valid[sel].tolist()
            pos = 0
        i = order[pos]; pos += 1
        return i
    def draw():
        if no_replacement:
            return next_index()
        if probs is None:
            return int(torch.randint(0, len(encoded), (1,), generator=g))
        return int(torch.multinomial(probs, 1, replacement=True, generator=g))

    per = bs * (seq + 1)
    if pack:
        log(f"打包模式：每步 {bs}×{seq} = {per:,} 位置；使用 block-diagonal attention mask")
        bx, bl, bd = [], [], []
        have, doc_id = 0, 0
        for _ in range(steps):
            while have < per:
                i = draw(); x, l = encoded[i]
                bx.append(x); bl.append(l)
                bd.append(torch.full((int(x.numel()),), doc_id, dtype=torch.long))
                doc_id += 1; have += int(x.numel())
            fx, fl, fd = torch.cat(bx), torch.cat(bl), torch.cat(bd)
            cx, cl, cd = fx[:per].view(bs, seq + 1), fl[:per].view(bs, seq + 1), fd[:per].view(bs, seq + 1)
            rx, rl, rd = fx[per:], fl[per:], fd[per:]
            if rx.numel():
                bx, bl, bd = [rx], [rl], [rd]
            else:
                bx, bl, bd = [], [], []
            have = int(rx.numel())
            d = cd[:, :seq]
            causal = torch.ones(seq, seq, dtype=torch.bool).tril()
            mask = (d[:, :, None] == d[:, None, :]) & causal.unsqueeze(0)
            yield cx[:, :seq].cuda(), cl[:, 1:seq + 1].cuda(), mask.unsqueeze(1).cuda()
        return

    for _ in range(steps):
        idx = [draw() for _ in range(bs)]
        xs, ls = [], []
        for i in idx:
            x, l = encoded[i]
            pad = seq + 1 - x.numel()
            xs.append(torch.cat([x, torch.zeros(pad, dtype=torch.long)]))
            ls.append(torch.cat([l, torch.full((pad,), -100, dtype=torch.long)]))
        X = torch.stack(xs)[:, :seq].cuda()
        Y = torch.stack(ls)[:, 1:seq + 1].cuda()
        yield X, Y, None

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default="<CKPT_DIR>/tokenizer65k/tokenizer.json",
                    help="我们的 65k tokenizer.json")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--pack", type=int, default=0,
                    help="1=打包（把多条样本首尾相接塞满 seq，消除 pad 浪费）。"
                         "步数口径随之改变：1 遍 ≈ 总token/(batch×seq)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=100)
    #: 2026-11-18：中途存点（做「评测在训练回路里」的 capability 轨迹用）。
    #: 0 = 只在结束时存；>0 = 每 N 步额外存 <out>.step{N}.pt（model-only，约 6 GB）
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--no-replacement", action="store_true", help="每个 epoch 无放回 shuffle；一个 epoch 覆盖全部行")
    ap.add_argument("--token-mix", action="store_true", help="--mix 按期望 token 份额加权（w/token 数）；日志另报数据实际 token 份额")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lora-r", type=int, default=8, help="LoRA rank on attention (0 = no LoRA)")
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--lora-targets", default="wq,wk,wv,wo")
    #: ⭐ 2026-11-10：份额权重。数据只留唯一一份，代码 ×3 这种「量」由这里给，
    #:    不再靠复制行（见 `_parse_mix`）。不给就是原来的均匀采样，逐位不变。
    ap.add_argument("--mix", default="",
                    help='JSON 采样权重，如 \'{"code*": 3.0, "cot_math": 1.5, "default": 1.0}\'')
    args = ap.parse_args()

    from tokenizers import Tokenizer  # noqa: PLC0415
    tok = Tokenizer.from_file(args.tok)

    _raw = pathlib.Path(args.sft).read_text(encoding="utf-8").lstrip()
    try:
        _obj = json.loads(_raw)
        rows = _obj["sft"] if isinstance(_obj, dict) else _obj
    except json.JSONDecodeError:
        #: 2026-11-16：混料脚本写出的是 **jsonl**（一行一条）；整段解析会报 Extra data
        rows = [json.loads(x) for x in _raw.splitlines() if x.strip()]
    #: 2026-11-16：混料脚本写出的是 **jsonl**（一行一条），这里一并支持
        rows = [json.loads(x) for x in _raw.splitlines() if x.strip()]
    log(f"SFT {len(rows):,} 条 · steps {args.steps} · batch {args.batch} · seq {args.seq} · lr {args.lr}")
    model, cfg = build_from_ckpt(pathlib.Path(args.init))
    n_layer = len(model.blocks)
    targets = [t.strip() for t in args.lora_targets.split(",") if t.strip()]
    lora_expected = 0
    if args.lora_r > 0:
        for block in model.blocks:
            attn = block.attn
            for t in targets:
                base = getattr(attn, t)
                if not isinstance(base, nn.Linear):
                    raise RuntimeError(f"--lora-targets: {t} is not nn.Linear")
                lora_expected += args.lora_r * (base.in_features + base.out_features)
                setattr(attn, t, LoRALinear(base, args.lora_r, args.lora_alpha))
        for name, p in model.named_parameters():
            p.requires_grad = bool(MLP_PARAM_RE.fullmatch(name) or "lora_A" in name or "lora_B" in name)
    else:
        for name, p in model.named_parameters():
            p.requires_grad = bool(MLP_PARAM_RE.fullmatch(name))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_par = sum(p.numel() for p in model.parameters())
    n_mlp_tensors = sum(1 for n, p in model.named_parameters() if p.requires_grad and MLP_PARAM_RE.fullmatch(n))
    n_lora_tensors = sum(1 for n, p in model.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n))
    mlp_params = sum(p.numel() for n, p in model.named_parameters() if MLP_PARAM_RE.fullmatch(n))
    lora_params = sum(p.numel() for n, p in model.named_parameters() if "lora_A" in n or "lora_B" in n)
    expected = 3 * int(cfg["d"]) * int(cfg["hidden"]) * n_layer
    log(f"MLP+LoRA({args.lora_r})：trainable {trainable:,} / total {total_par:,} "
        f"({trainable / total_par:.1%}) · MLP 张量 {n_mlp_tensors} · LoRA 张量 {n_lora_tensors} · "
        f"MLP 期望 {expected:,} · LoRA {lora_params:,} (期望 {lora_expected:,})")
    if n_mlp_tensors != 3 * n_layer or mlp_params != expected or lora_params != lora_expected:
        raise RuntimeError(
            f"freeze check failed: mlp_tensors={n_mlp_tensors} expected={3 * n_layer}, "
            f"mlp_params={mlp_params} expected={expected}, "
            f"lora={lora_params} expected={lora_expected}"
        )
    n_par = sum(p.numel() for p in model.parameters())
    log(f"模型 {n_par:,} 参数 · arch={cfg.get('arch', 'legacy')} d={cfg.get('d')} L={cfg.get('layers')}")
    model = model.cuda()

    torch.backends.cuda.matmul.allow_tf32 = True
    mlp_ps = [p for n, p in model.named_parameters() if p.requires_grad and MLP_PARAM_RE.fullmatch(n)]
    lora_ps = [p for n, p in model.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
    groups = [{"params": mlp_ps, "base_lr": args.lr, "weight_decay": 0.05}]
    if lora_ps:
        groups.append({"params": lora_ps, "base_lr": args.lora_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.05, fused=True)
    model.train()
    t0 = time.time()
    seen = 0
    last_loss = None
    for step, (X, Y, doc_mask) in enumerate(make_batches(rows, tok, args.batch, args.seq,
                                               args.steps, seed=args.seed,
                                               mix=_parse_mix(args.mix),
                                               pack=bool(args.pack),
                                               no_replacement=bool(args.no_replacement),
                                               token_mix=bool(args.token_mix)), 1):
        mult = min(1.0, step / max(args.warmup, 1)) * 0.5 * (
            1 + math.cos(math.pi * min(1.0, step / args.steps)))
        lr = args.lr * mult
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(X, attn_mask=doc_mask)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   Y.view(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += int((Y != -100).sum())
        last_loss = float(loss.item())
        if step % args.log_every == 0 or step == args.steps:
            el = time.time() - t0
            log(f"  step {step}/{args.steps} loss {loss.item():.4f} · lr {lr:.2e} · lora {args.lora_lr * mult:.2e} · "
                f"{seen / el:,.0f} 答案token/s · 显存 {torch.cuda.max_memory_allocated() / 1e9:.1f}G")
        #: 中途存点：只给轨迹用，model-only，文件名带 step
        if args.save_every and step % args.save_every == 0 and step != args.steps:
            snap = pathlib.Path(str(args.out) + f".step{step}.pt")
            torch.save({"model": export_merged_state(model), "head": None,
                        "meta": {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg,
                                 "tokenizer": "tok65k", "sft_samples": len(rows),
                                 "steps": args.steps, "step": step, "lr": args.lr, "seq": args.seq}},
                       snap)
            log(f"  [轨迹] 存点 {snap.name}（{snap.stat().st_size / 1e9:.2f} GB）")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg, "tokenizer": "tok65k",
            "sft_samples": len(rows), "steps": args.steps, "lr": args.lr, "seq": args.seq,
            "batch": args.batch, "warmup": args.warmup, "pack": bool(args.pack),
            "no_replacement": bool(args.no_replacement), "seed": args.seed,
            "init": args.init, "final_loss": last_loss,
            "elapsed_sec": round(time.time() - t0, 1),
            "train_scope": {
                "kind": "lora_attn_mlp",
                "frozen": ["attention_base", "token_embedding_head", "rmsnorm", "qk_norm"],
                "trainable_pattern": "blocks.*.mlp.{w1,w2,w3}.weight + blocks.*.attn.{wq,wk,wv,wo}.lora_{A,B}",
                "trainable_params": trainable,
                "total_params": total_par,
                "trainable_tensors": n_mlp_tensors,
                "mlp_params": mlp_params,
                "lora_params": lora_params,
                "lora_tensors": n_lora_tensors,
                "lora": {"r": args.lora_r, "alpha": args.lora_alpha,
                         "targets": targets, "lr": args.lora_lr},
                "layers": n_layer,
            },
            "posttrain": {"eos_id": EOS, "sft_samples": len(rows), "steps": args.steps,
                          "lr": args.lr, "seq": args.seq, "train_scope": "lora_attn_mlp"}}
    torch.save({"model": export_merged_state(model), "head": None, "meta": meta}, out)
    if args.lora_r > 0:
        torch.save({"lora": lora_state(model),
                    "meta": {"init": args.init, "steps": args.steps, "lora": meta["train_scope"]["lora"]}},
                   str(out) + ".lora.pt")
    log(f"已存 {out}（{out.stat().st_size / 1e9:.2f} GB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
