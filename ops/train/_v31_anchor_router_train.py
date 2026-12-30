#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V31a S1a: train only the anchor+top-1 residual router (and residual gates).

Start point: the V30 6-expert Qwen3-MoE directory, keeping its trained router
rows as initialization.  V29 (expert index 1) is the always-on anchor; the
other five experts are routed with top-1 and a learned scalar residual gate.
Only `mlp.gate.weight` and `mlp.residual_gate` are trained; attention and all
expert MLPs are frozen.  No auxiliary load-balancing loss is used in this first
run (aux-loss-free-by-default); usage is logged every --log-every steps.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ops/train"))
from _v31_anchor_lib import (load_v31_model, collect_router_stats,  # noqa: E402
                              update_routing_bias)


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step <= warmup:
        return base * max(step, 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * t))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v30-dir", default="/root/autodl-tmp/moe_v30/router")
    ap.add_argument("--data", default="/root/autodl-tmp/sft_v20_extra/router_mix_v23.jsonl")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--out", default="/root/autodl-tmp/v31/v31a_router.pt")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--init-bias", type=float, default=-2.0)
    ap.add_argument("--anchor-index", type=int, default=1,
                    help="expert index kept always on; V31a/b used 1 (V29); "
                         "V46 soup-anchor uses 0 (SFT-Soup)")
    ap.add_argument("--auxfree-gamma", type=float, default=0.0,
                    help=">0 enables DeepSeek-V3-style aux-free routing bias "
                         "(selection-only bias; no aux loss)")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    tok = Tokenizer.from_file(a.tok)
    raw = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    examples = []
    skips = collections.Counter()
    for r in raw:
        q = tok.encode(str(r["prompt"])).ids
        ans = tok.encode(str(r["answer"])).ids + [1]
        if len(q) < 1 or len(ans) < 2 or len(q) >= a.seq - 8:
            skips["prompt_too_long_or_empty"] += 1
            continue
        ids = (q + ans)[:a.seq]
        labels = ([-100] * min(len(q), a.seq) + ans)[:len(ids)]
        if sum(1 for x in labels if x != -100) < 2:
            skips["no_answer_labels"] += 1
            continue
        examples.append((ids, labels, str(r.get("group", "?"))))
    print(f"examples={len(examples)} skips={dict(skips)}", flush=True)

    print("loading V30 MoE + anchor patch", flush=True)
    model = load_v31_model(a.v30_dir, anchor_index=a.anchor_index, anchor_only=False,
                           init_bias=a.init_bias, monitor=True, device="cuda",
                           dtype=torch.bfloat16)
    trainable = []
    for name, p in model.named_parameters():
        p.requires_grad = ("mlp.gate.weight" in name) or ("mlp.residual_gate" in name)
        if p.requires_grad:
            trainable.append((name, p))
    print(f"trainable tensors={len(trainable)} params={sum(p.numel() for _, p in trainable):,}", flush=True)
    model.train()
    opt = torch.optim.AdamW([p for _, p in trainable], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)

    out_p = pathlib.Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hist_p = out_p.with_suffix(".history.jsonl")
    hist_f = hist_p.open("w", encoding="utf-8")
    loss_hist = collections.deque(maxlen=50)
    rng = random.Random(a.seed)
    order = list(range(len(examples)))
    pos = 0
    t0 = time.time()
    last_stats = None

    def next_batch():
        nonlocal pos, order
        batch = []
        while len(batch) < a.batch:
            if pos >= len(order):
                rng.shuffle(order)
                pos = 0
            batch.append(examples[order[pos]])
            pos += 1
        return batch

    for step in range(1, a.steps + 1):
        batch = next_batch()
        maxlen = max(len(x[0]) for x in batch)
        input_ids = torch.zeros((len(batch), maxlen), dtype=torch.long)
        labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for bi, (ids, lab, _) in enumerate(batch):
            L = len(ids)
            input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
            labels[bi, :L] = torch.tensor(lab, dtype=torch.long)
            attn[bi, :L] = 1
        input_ids, labels, attn = input_ids.cuda(), labels.cuda(), attn.cuda()
        lr = lr_at(step, a.steps, a.warmup, a.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attn, labels=labels,
                    output_router_logits=False, use_cache=False)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        opt.step()
        if a.auxfree_gamma > 0:
            update_routing_bias(model, a.auxfree_gamma)
        loss_hist.append(float(loss.detach()))

        if (step % a.log_every == 0) or step == a.steps or step == 1:
            stats = collect_router_stats(model, n_experts=6)
            last_stats = stats
            rec = {"step": step, "loss": round(sum(loss_hist) / len(loss_hist), 5), "lr": lr,
                   "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                   "elapsed_sec": round(time.time() - t0, 1), **stats}
            hist_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            hist_f.flush()
            shares = " ".join(f"e{i}:{s:.3f}" for i, s in enumerate(stats["route_share"]))
            extra = (f" HL {stats['load_entropy']:.3f} HG {stats['gate_entropy']:.3f} "
                     f"cv {stats['load_cv']:.3f} mm {stats['max_min']:.2f} "
                     f"dead {stats['dead_count']} bias|max {stats['bias_abs_mean']:.4f}/"
                     f"{stats['bias_max_abs']:.3f}") if "load_entropy" in stats else ""
            print(f"[{time.strftime('%H:%M:%S')}] step {step}/{a.steps} "
                  f"loss {rec['loss']:.4f} lr {lr:.2e} mem {rec['gpu_mem_gb']:.1f}G "
                  f"g {stats['mean_g']:.4f} p {stats['mean_p']:.4f} | routed {shares}"
                  f"{extra}", flush=True)
        if a.save_every and step % a.save_every == 0 and step != a.steps:
            snap = out_p.with_name(out_p.stem + f"_step{step}.pt")
            torch.save({"state": {n: p.detach().cpu() for n, p in trainable}}, snap)
            print(f"      saved {snap}", flush=True)

    hist_f.close()
    state = {n: p.detach().cpu() for n, p in trainable}
    if a.auxfree_gamma > 0:
        state.update({n: b.detach().cpu() for n, b in model.named_buffers()
                      if n.endswith("routing_bias")})
    meta = {"steps": a.steps, "batch": a.batch, "seq": a.seq, "lr": a.lr,
            "warmup": a.warmup, "seed": a.seed, "init_bias": a.init_bias,
            "anchor_index": a.anchor_index,
            "v30_dir": a.v30_dir, "data": a.data, "examples": len(examples),
            "auxfree_gamma": a.auxfree_gamma,
            "final_loss": sum(loss_hist) / len(loss_hist) if loss_hist else None,
            "final_stats": last_stats, "elapsed_sec": round(time.time() - t0, 1),
            "history": str(hist_p)}
    torch.save({"state": state, "meta": meta}, out_p)
    out_p.with_suffix(".train.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
    print("done", json.dumps({"final_loss": meta["final_loss"], "elapsed_sec": meta["elapsed_sec"],
                              "final_stats": last_stats}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
