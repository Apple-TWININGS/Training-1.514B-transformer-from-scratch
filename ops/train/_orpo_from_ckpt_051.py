# -*- coding: utf-8 -*-
"""ORPO 偏好优化（单模型、无 reference）：从任意 ckpt 起，用 (prompt, chosen, rejected) 教边界。

L = -logP(chosen) + λ · softplus(-(logP(chosen) - logP(rejected)))
logP 为答案 token 的平均 logprob。

用法：
  python ops/train/_orpo_from_ckpt_051.py --init .../sft_safety-boost.pt \
      --pairs ops/safety/targeted_refusal_dpo_v1.jsonl --out .../sft_orpo-boundary-b100.pt \
      --steps 300 --lr 5e-6 --lam 0.15
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "<HOME>/repo")

spec = importlib.util.spec_from_file_location("sftmod", "<HOME>/repo/ops/train/_sft_from_ckpt_051.py")
sftmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sftmod)
build_from_ckpt = sftmod.build_from_ckpt
TOK = sftmod.TOK
EOS = sftmod.EOS


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_pairs(path: str) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("prompt") and r.get("chosen") and r.get("rejected"):
            rows.append(r)
    return rows


def encode(tok, prompt: str, answer: str, max_len: int = 1024):
    p = tok.encode(prompt).ids
    a = tok.encode(answer).ids + [EOS]
    p = p[-(max_len - len(a) - 1):] if len(p) + len(a) > max_len else p
    ids = p + a
    labels = [-100] * len(p) + a
    return ids, labels


def collate(seqs):
    n = max(len(s[0]) for s in seqs)
    ids = torch.full((len(seqs), n), 1, dtype=torch.long)
    lab = torch.full((len(seqs), n), -100, dtype=torch.long)
    for i, (x, y) in enumerate(seqs):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
    return ids, lab


def seq_logp(model, ids, lab):
    logits = model(ids)
    lp = F.log_softmax(logits.float(), dim=-1)
    tgt = lab.clamp(min=0).unsqueeze(-1)
    tok_lp = lp.gather(-1, tgt).squeeze(-1)
    mask = (lab != -100).float()
    return (tok_lp * mask).sum(1) / mask.sum(1).clamp(min=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--lam", type=float, default=0.15)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()

    pairs = load_pairs(args.pairs)
    log(f"pairs {len(pairs)}")
    tok = None
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)

    model, cfg = build_from_ckpt(pathlib.Path(args.init))
    model = model.cuda()
    log(f"model {sum(p.numel() for p in model.parameters()):,}")
    torch.backends.cuda.matmul.allow_tf32 = True
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.05, fused=True)
    model.train()
    rnd = random.Random(args.seed)
    t0 = time.time()
    idx = 0
    for step in range(1, args.steps + 1):
        batch = []
        while len(batch) < args.batch:
            r = pairs[idx % len(pairs)]
            idx += 1
            try:
                c_ids, c_lab = encode(tok, r["prompt"], r["chosen"])
                j_ids, j_lab = encode(tok, r["prompt"], r["rejected"])
            except Exception:
                continue
            batch.append((c_ids, c_lab, j_ids, j_lab))
        if not batch:
            continue
        cI, cL = collate([(b[0], b[1]) for b in batch])
        jI, jL = collate([(b[2], b[3]) for b in batch])
        lr = args.lr * min(1.0, step / max(args.warmup, 1)) * 0.5 * (
            1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp_c = seq_logp(model, cI.cuda(), cL.cuda())
            lp_r = seq_logp(model, jI.cuda(), jL.cuda())
            loss = -lp_c.mean() + args.lam * F.softplus(-(lp_c - lp_r)).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % args.log_every == 0 or step == args.steps:
            el = time.time() - t0
            log(f"  step {step}/{args.steps} loss {loss.item():.4f} "
                f"lp_c {lp_c.mean().item():.4f} lp_r {lp_r.mean().item():.4f} "
                f"lr {lr:.2e} · {step/el:.1f} step/s · 显存 {torch.cuda.max_memory_allocated()/1e9:.1f}G")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "head": None,
                "meta": {"arch": cfg.get("arch", "legacy"), "arch_cfg": cfg,
                         "tokenizer": "tok65k", "method": "orpo", "steps": args.steps,
                         "lr": args.lr, "lam": args.lam, "pairs": len(pairs)}},
               out)
    log(f"已存 {out}（{out.stat().st_size/1e9:.2f} GB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
