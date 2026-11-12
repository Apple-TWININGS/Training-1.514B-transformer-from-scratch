#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SFT A/B 训练器（2026-11-12）：LoRA + 权重采样 + 文本回放 + 留出验证

为什么新写一个而不是改 `_sft_from_ckpt_051.py`
--------------------------------------------
老脚本是全量微调、没有留出验证、没有回放。A/B 实验要求两次跑法**完全一致**、
且能对比"过拟合到模板"的风险，所以把这几件事一次做进同一个脚本，老脚本保持不动。

相对老脚本的差异：
  1. `--lora-r`：只训低秩增量（默认 0 = 全量微调，行为与老脚本等价）
  2. `--mix`：按 tag 的采样权重（复用老脚本语义：精确名 > 前缀* > default）
  3. `--replay-bin`：按比例混入预训练 token 窗口（只算 LM loss），锚住语言分布
  4. `--eval-every`：在**留出的 2,000 条**上算 val loss（不参与训练）
  5. `--epochs`：按行数自动算 steps（`ceil(rows/batch) * epochs`）

用法
----
    python ops/train/_sft_ab_train.py \
        --init /root/autodl-tmp/ckpt_31b_v2/latest.pt \
        --sft /root/autodl-tmp/sft/sft_general_v5.json \
        --out /root/autodl-tmp/sft_ab/B_general_v5.pt \
        --epochs 1 --batch 48 --seq 384 --lr 1e-5 \
        --lora-r 16 --lora-alpha 32 --replay-bin /root/autodl-tmp/corpus-v21/mnbvc_clean/shard_000.bin \
        --replay-ratio 0.12 --eval-every 2000
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402

EOS = 1
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


#: ── 建模（从权重反推架构，逻辑与 _sft_from_ckpt_051.build_from_ckpt 一致） ──
def build_from_ckpt(path: pathlib.Path):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    meta = ck.get("meta") or {}
    cfg = dict(meta.get("arch_cfg") or {})
    m = ck["model"]
    tok = m.get("tok_emb.weight")
    if tok is not None and tok.dim() == 2:
        cfg["vocab"], cfg["d"] = int(tok.shape[0]), int(tok.shape[1])
    wpe = m.get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else int(cfg.get("max_seq") or 2048)
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    if layers:
        cfg["layers"] = layers
    wq, wk = m.get("blocks.0.attn.wq.weight"), m.get("blocks.0.attn.wk.weight")
    if wq is not None and wk is not None:
        d = int(wq.shape[0])
        n_head = int(cfg.get("heads") or d // 64)
        cfg["heads"] = n_head
        cfg["kv_heads"] = max(1, int(round(n_head * int(wk.shape[0]) / max(wq.shape[1], 1))))
    fc = m.get("blocks.0.mlp.fc.weight")
    if fc is not None and fc.dim() == 2:
        cfg["hidden"] = int(fc.shape[0])
    cfg["arch"] = "modern" if wpe is None else (cfg.get("arch") or "legacy")
    cfg.setdefault("tie", False)
    log(f"架构（权重反推）: {cfg}")
    model = GPT500(vocab=int(cfg["vocab"]), d=int(cfg["d"]), n_layer=int(cfg["layers"]),
                   n_head=int(cfg["heads"]), n_kv=int(cfg["kv_heads"]),
                   hidden=int(cfg["hidden"]), max_seq=max(max_seq, 2048),
                   modern=str(cfg.get("arch")) == "modern", tie=bool(cfg.get("tie", False)))
    sd = {k: v.float() for k, v in ck["model"].items() if torch.is_tensor(v)}
    head = ck.get("head")
    if isinstance(head, dict):
        sd.update({k: v.float() for k, v in head.items() if torch.is_tensor(v)})
    missing, unexpected = model.load_state_dict(sd, strict=False)
    log(f"装权重：缺失 {len(missing)} · 多余 {len(unexpected)}")
    return model, cfg


#: ── LoRA ──
class LoRALinear(torch.nn.Module):
    """`y = W x + (alpha/r) · B A x`，只训 A/B。"""

    def __init__(self, base: torch.nn.Linear, r: int, alpha: float, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scale = r, alpha / max(1, r)
        self.A = torch.nn.Parameter(torch.zeros(r, base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r))
        torch.nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        torch.nn.init.zeros_(self.B)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        y = self.base(x)
        z = self.drop(x).to(self.A.dtype)
        return y + self.scale * ((z @ self.A.t()) @ self.B.t()).to(y.dtype)


def apply_lora(model, r: int, alpha: float, dropout: float, last_n: int = 0) -> int:
    import torch.nn as _nn
    blocks = [n for n, _ in model.named_modules() if n.startswith("blocks.") and n.count(".") == 1]
    total = len(blocks)
    n_wrapped = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, _nn.Linear):
            continue
        if last_n:
            parts = name.split(".")
            if len(parts) < 2 or not parts[1].isdigit():
                continue
            if int(parts[1]) < total - last_n:
                continue
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(mod, r, alpha, dropout))
        n_wrapped += 1
    return n_wrapped


#: ── 采样权重 ──
def parse_mix(s: str) -> dict:
    if not s.strip():
        return {}
    return {str(k): float(v) for k, v in json.loads(s).items()}


def row_weight(tag: str, mix: dict) -> float:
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


def encode_rows(rows, tok, seq: int):
    enc, tags = [], []
    for r in rows:
        q = tok.encode(str(r["prompt"])).ids
        a = tok.encode(str(r["answer"])).ids + [EOS]
        if len(a) < 2:
            continue
        ids = (q + a)[: seq + 1]
        lab = ([-100] * min(len(q), seq) + a)[: len(ids)]
        if len(ids) < 16:
            continue
        enc.append((torch.tensor(ids), torch.tensor(lab)))
        tags.append(str(r.get("tag") or ""))
    return enc, tags


class Replay:
    """从预训练 .bin（uint16）随机取窗口，作为 LM 回放批。"""

    def __init__(self, path: str, seq: int, ratio: float, seed: int = 0):
        self.ratio, self.seq = ratio, seq
        self.data = None
        if not path or ratio <= 0:
            return
        import numpy as np
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        log(f"回放源 {path} · {len(self.data):,} token · 比例 {ratio:.0%}")
        self.rng = random.Random(seed)

    def maybe(self):
        if self.data is None:
            return None
        if self.rng.random() > self.ratio:
            return None
        i = self.rng.randrange(0, max(1, len(self.data) - self.seq - 2))
        x = torch.from_numpy(self.data[i:i + self.seq].astype("int64"))
        y = torch.from_numpy(self.data[i + 1:i + 1 + self.seq].astype("int64"))
        return x.unsqueeze(0), y.unsqueeze(0)


def make_batches(enc, tags, tok, bs, seq, steps, seed, mix, replay):
    g = torch.Generator().manual_seed(seed)
    w = torch.tensor([row_weight(t, mix or {}) for t in tags], dtype=torch.float64)
    probs = (w / w.sum()) if (mix and float(w.sum()) > 0) else None
    if probs is not None:
        cnt = {}
        for t, wi in zip(tags, w.tolist()):
            cnt[t] = cnt.get(t, 0) + wi
        tot = sum(cnt.values())
        log("采样权重：" + " · ".join(f"{k} {v / tot:.1%}"
                                   for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:6]))
    for _ in range(steps):
        rp = replay.maybe()
        if rp is not None:
            yield "replay", rp[0].cuda(), rp[1].cuda()
            continue
        idx = (torch.multinomial(probs, bs, replacement=True, generator=g).tolist()
               if probs is not None else torch.randint(0, len(enc), (bs,)).tolist())
        xs, ls = [], []
        for i in idx:
            x, l = enc[i]
            pad = seq + 1 - x.numel()
            xs.append(torch.cat([x, torch.zeros(pad, dtype=torch.long)]))
            ls.append(torch.cat([l, torch.full((pad,), -100, dtype=torch.long)]))
        yield "sft", torch.stack(xs)[:, :seq].cuda(), torch.stack(ls)[:, 1:seq + 1].cuda()


@torch.no_grad()
def eval_loss(model, enc, seq: int, n: int = 400) -> float:
    model.eval()
    tot, cnt = 0.0, 0
    for x, l in enc[:n]:
        #: 和训练批一样先补齐到 seq+1，再切前 seq 位（否则 logits 与 target 差 1 位）
        pad = seq + 1 - x.numel()
        xx = torch.cat([x, torch.zeros(max(0, pad), dtype=torch.long)])
        ll = torch.cat([l, torch.full((max(0, pad),), -100, dtype=torch.long)])
        x = xx.unsqueeze(0).cuda()[:, :seq]
        y = ll.unsqueeze(0).cuda()[:, 1:seq + 1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   y.view(-1), ignore_index=-100)
        tot += float(loss)
        cnt += 1
    model.train()
    return tot / max(1, cnt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=0, help="直接指定步数（覆盖 epochs）")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--seq", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-rows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--mix", default="")
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-last-n", type=int, default=0)
    ap.add_argument("--replay-bin", default="")
    ap.add_argument("--replay-ratio", type=float, default=0.0)
    a = ap.parse_args()

    from tokenizers import Tokenizer  # noqa: PLC0415
    tok = Tokenizer.from_file(TOK)
    rows = json.loads(pathlib.Path(a.sft).read_text(encoding="utf-8"))["sft"]
    random.Random(a.seed).shuffle(rows)
    held = rows[: a.eval_rows]
    rows = rows[a.eval_rows:]
    enc, tags = encode_rows(rows, tok, a.seq)
    enc_held, _ = encode_rows(held, tok, a.seq)
    steps = a.steps or int(math.ceil(len(rows) / max(1, a.batch) * a.epochs))
    log(f"SFT {len(rows):,} 条（留出 {len(held):,}）· 可用 {len(enc):,} · "
        f"steps {steps:,} · batch {a.batch} · seq {a.seq} · lr {a.lr}")

    model, cfg = build_from_ckpt(pathlib.Path(a.init))
    n_par = sum(p.numel() for p in model.parameters())
    model = model.cuda()
    if a.lora_r > 0:
        n_w = apply_lora(model, a.lora_r, a.lora_alpha, a.lora_dropout, a.lora_last_n)
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"LoRA r={a.lora_r} · 包裹 {n_w} Linear · 可训 {n_tr:,}（{n_tr / n_par:.3%}）")

    params = [p for p in model.parameters() if p.requires_grad] if a.lora_r > 0 \
        else list(model.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    replay = Replay(a.replay_bin, a.seq, a.replay_ratio, a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model.train()
    t0, seen, best = time.time(), 0, None
    val0 = eval_loss(model, enc_held, a.seq)
    log(f"起始留出 loss {val0:.4f}")
    for step, (kind, X, Y) in enumerate(make_batches(enc, tags, tok, a.batch, a.seq, steps,
                                                     a.seed, parse_mix(a.mix), replay), 1):
        lr = a.lr * min(1.0, step / max(a.warmup, 1)) * 0.5 * (
            1 + math.cos(math.pi * min(1.0, step / steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(X)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   Y.view(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += int((Y != -100).sum())
        if step % a.log_every == 0 or step == steps:
            el = max(1e-9, time.time() - t0)
            log(f"  step {step}/{steps} [{kind}] loss {loss.item():.4f} · lr {lr:.2e} · "
                f"{seen / el:,.0f} tok/s · 显存 {torch.cuda.max_memory_allocated() / 1e9:.1f}G")
        if a.eval_every and step % a.eval_every == 0:
            v = eval_loss(model, enc_held, a.seq)
            log(f"  [eval] step {step} · 留出 loss {v:.4f}（起始 {val0:.4f}，"
                f"{'↑ 过拟合风险' if v > val0 * 1.10 else '正常'}）")
            best = v
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg, "tokenizer": "tok65k",
            "sft_samples": len(rows), "steps": steps, "lr": a.lr, "seq": a.seq,
            "lora": {"r": a.lora_r, "alpha": a.lora_alpha} if a.lora_r > 0 else None,
            "replay": a.replay_ratio, "val_loss_start": val0,
            "posttrain": {"eos_id": EOS, "sft_samples": len(rows), "steps": steps,
                          "lr": a.lr, "seq": a.seq}}
    torch.save({"model": model.state_dict(), "head": None, "meta": meta}, out)
    log(f"已存 {out}（{out.stat().st_size / 1e9:.2f} GB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
