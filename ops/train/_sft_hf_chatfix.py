# -*- coding: utf-8 -*-
"""SFT an arbitrary HF causal LM (e.g. Puro-2B-Base) with the 295 chatfix recipe.

Same recipe as ops/train/_sft_from_ckpt_051.py:
  - prompt tokens masked (-100), loss on answer + EOS only
  - pack 8 x 1024 real tokens per step, 7,697 steps (2 epochs of chatfix)
  - lr 2.5e-6, warmup 100, cosine to 0, AdamW(0.9, 0.95), wd 0.05
  - optional --mix tag sampling weights
Output: HF model dir + tokenizer.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MIX_295 = ('{"empathy*":3.0,"crisis*":2.5,"eq_curated*":2.5,"speech*":2.0,"greet*":2.0,'
           '"identity*":3.0,"helpful*":2.0,"english_v4*":1.5,"tool_v4*":1.2,'
           '"creative_v4*":1.5,"fmt*":2.0,"halluc*":3.0,"honest*":3.0,"safety_v4*":1.5,'
           '"tool_call":1.0,"code*":0.8,"know":0.6,"knowledge":0.6,"cot*":0.6,'
           '"biz":0.6,"k12":0.8,"translation":1.0,"default":1.0}')


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=7697)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2.5e-6)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--mix", default=MIX_295)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=0)
    a = ap.parse_args()

    mix = json.loads(a.mix) if a.mix.strip() else {}
    log(f"loading {a.init}")
    tok = AutoTokenizer.from_pretrained(a.init, trust_remote_code=True)
    eos = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16,
                                                 device_map="cuda", trust_remote_code=True)
    model.train()
    torch.backends.cuda.matmul.allow_tf32 = True
    log(f"model params {sum(p.numel() for p in model.parameters()):,} · eos {eos}")

    rows = [json.loads(l) for l in open(a.sft, encoding="utf-8") if l.strip()]
    log(f"SFT {len(rows):,} rows · steps {a.steps} · lr {a.lr}")
    encoded, tags = [], []
    t0 = time.time()
    for r in rows:
        q = tok(str(r.get("prompt") or ""), add_special_tokens=False)["input_ids"]
        an = tok(str(r.get("answer") or ""), add_special_tokens=False)["input_ids"] + [eos]
        if len(an) < 2:
            continue
        ids = (q + an)[: a.seq + 1]
        lab = ([-100] * min(len(q), a.seq) + an)[: len(ids)]
        if len(ids) < 16:
            continue
        encoded.append((torch.tensor(ids), torch.tensor(lab)))
        tags.append(str(r.get("tag") or ""))
    log(f"可用样本 {len(encoded):,} / {len(rows):,} · tokenize {time.time()-t0:.1f}s")

    w = torch.tensor([row_weight(t, mix) for t in tags], dtype=torch.float64)
    probs = (w / w.sum()) if mix and float(w.sum()) > 0 else None
    if probs is not None:
        counts = {}
        for t, wi in zip(tags, w.tolist()):
            counts[t] = counts.get(t, 0.0) + wi
        tot = sum(counts.values())
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:6]
        log("采样权重生效：" + " · ".join(f"{k} {v/tot:.1%}" for k, v in top))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    g = torch.Generator().manual_seed(a.seed)
    per = a.batch * (a.seq + 1)
    bx, bl, have = [], [], 0
    seen = 0
    t0 = time.time()

    def next_batch():
        nonlocal bx, bl, have
        while have < per:
            if probs is None:
                i = int(torch.randint(0, len(encoded), (1,), generator=g))
            else:
                i = int(torch.multinomial(probs, 1, replacement=True, generator=g))
            x, l = encoded[i]
            bx.append(x)
            bl.append(l)
            have += int(x.numel())
        fx, fl = torch.cat(bx), torch.cat(bl)
        cx, cl = fx[:per].view(a.batch, a.seq + 1), fl[:per].view(a.batch, a.seq + 1)
        rx, rl = fx[per:], fl[per:]
        if rx.numel():
            bx, bl = [rx], [rl]
        else:
            bx, bl = [], []
        have = int(rx.numel())
        return cx[:, : a.seq].cuda(), cl[:, 1: a.seq + 1].cuda()

    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / max(a.warmup, 1)) * 0.5 * (
            1 + math.cos(math.pi * min(1.0, step / a.steps)))
        for grp in opt.param_groups:
            grp["lr"] = lr
        X, Y = next_batch()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(X).logits
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), Y.view(-1),
                                   ignore_index=-100)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += int((Y != -100).sum())
        if step % a.log_every == 0 or step == a.steps:
            el = time.time() - t0
            log(f"  step {step}/{a.steps} loss {loss.item():.4f} · lr {lr:.2e} · "
                f"{seen/el:,.0f} 答案token/s · 显存 {torch.cuda.max_memory_allocated()/1e9:.1f}G")

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    log(f"saved HF model to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
