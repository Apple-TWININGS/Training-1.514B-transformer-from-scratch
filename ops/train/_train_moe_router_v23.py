#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Router-only training for the 6-expert V23 MoE with live load monitoring.

All shared / expert weights are frozen; only each layer's ``mlp.gate.weight``
is trained. Loss = LM loss (answer tokens only) + ``router_aux_loss_coef`` *
load-balancing aux loss (config: 0.02 for V23, vs 0.01 in V22).

Monitoring (every --log-every steps, also written to history JSONL):
    * expert mean softmax gate probability (all tokens, all layers);
    * expert top-k selection share (share of selected slots);
    * expert mean normalized top-k gate weight;
    * load CV = std(selection share) / mean(selection share), min/max share,
      number of experts with selection share < 1% ("dead");
    * per-group (general, code_tool, story, creative, reasoning, english)
      selection shares and mean probabilities, so we can see whether the
      router actually uses the English / reasoning experts.

The 4 V22 experts stay unchanged; only the two new MLP-only experts are added,
so routing differences can be attributed to the expert set / aux / steps.

Usage:
    python ops/train/_train_moe_router_v23.py \
        --init <CKPT_DIR>/moe_v23/init \
        --data <CKPT_DIR>/sft_v20_extra/router_mix_v23.jsonl \
        --tok <CKPT_DIR>/tokenizer65k/tokenizer.json \
        --out <CKPT_DIR>/moe_v23/router \
        --steps 6000 --batch 4 --seq 2048 --lr 1e-3 \
        --router-dir <CKPT_DIR>/moe_v23
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import time

import torch


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step <= warmup:
        return base * step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * t))


def router_stats(router_logits, groups, lengths, num_experts: int, top_k: int,
                 norm_topk_prob: bool) -> dict:
    """Aggregate router use over all layers and valid (non-padding) tokens."""
    E, k = num_experts, top_k
    B = len(groups)
    sum_prob = torch.zeros(E, dtype=torch.float64)
    sum_sel = torch.zeros(E, dtype=torch.float64)
    sum_w = torch.zeros(E, dtype=torch.float64)
    group_prob: dict[str, torch.Tensor] = {}
    group_sel: dict[str, torch.Tensor] = {}
    group_w: dict[str, torch.Tensor] = {}
    group_tok: collections.Counter = collections.Counter()
    for g, L in zip(groups, lengths):
        group_tok[g] += int(L)
    n_tokens = sum(int(x) for x in lengths)
    n_layers = 0
    for rl in router_logits:
        if rl.dim() == 2:
            r = rl.view(B, rl.shape[0] // B, E)
        elif rl.dim() == 3:
            r = rl
        else:
            continue
        n_layers += 1
        probs = torch.softmax(r.float(), dim=-1)
        top = torch.topk(probs, k, dim=-1)
        idx = top.indices
        vals = top.values
        if norm_topk_prob:
            w = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        else:
            w = vals
        for b in range(B):
            L = int(lengths[b])
            if L <= 0:
                continue
            pr = probs[b, :L]
            ii = idx[b, :L]
            ww = w[b, :L]
            sum_prob += pr.sum(0).double().cpu()
            counts = torch.bincount(ii.reshape(-1), minlength=E).double().cpu()
            sum_sel += counts
            wsum = torch.zeros(E, dtype=torch.float64)
            for kk in range(k):
                wsum.scatter_add_(0, ii[:, kk].cpu(), ww[:, kk].double().cpu())
            sum_w += wsum
            g = groups[b]
            group_prob[g] = group_prob.get(g, torch.zeros(E, dtype=torch.float64)) + pr.sum(0).double().cpu()
            group_sel[g] = group_sel.get(g, torch.zeros(E, dtype=torch.float64)) + counts
            group_w[g] = group_w.get(g, torch.zeros(E, dtype=torch.float64)) + wsum
    # every valid token goes through every layer once
    denom = max(1, n_tokens * n_layers)
    mean_prob = (sum_prob / denom)
    sel_share = sum_sel / max(1e-9, denom * k)
    weight_share = sum_w / denom
    mean = float(sel_share.mean())
    cv = float(sel_share.std(unbiased=False) / mean) if mean > 0 else 0.0
    dead = int((sel_share < 0.01).sum().item())
    out = {
        "n_layers": n_layers,
        "n_tokens_valid": n_tokens,
        "mean_prob": [round(float(x), 5) for x in mean_prob],
        "topk_share": [round(float(x), 5) for x in sel_share],
        "topk_weight_share": [round(float(x), 5) for x in weight_share],
        "load_cv": round(cv, 5),
        "load_max_min_ratio": round(float(sel_share.max() / sel_share.min().clamp_min(1e-9)), 3),
        "dead_experts_lt1pct": dead,
        "groups": {},
    }
    for g in group_tok:
        gt = max(1, group_tok[g] * n_layers)
        gp = group_prob[g] / gt
        gs = group_sel[g] / max(1e-9, gt * k)
        gw = group_w[g] / gt
        out["groups"][g] = {
            "n_tokens": int(group_tok[g]),
            "mean_prob": [round(float(x), 5) for x in gp],
            "topk_share": [round(float(x), 5) for x in gs],
            "topk_weight_share": [round(float(x), 5) for x in gw],
            "top_expert": int(gs.argmax().item()),
            "top_share": round(float(gs.max().item()), 5),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--router-dir", default="", help="directory for router weight snapshots (default: --out parent)")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--aux-coef", type=float, default=None,
                    help="override model.config.router_aux_loss_coef")
    ap.add_argument("--history", default="", help="router usage history JSONL")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    from transformers import Qwen3MoeForCausalLM

    torch.manual_seed(a.seed)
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

    print("loading model", flush=True)
    model = Qwen3MoeForCausalLM.from_pretrained(a.init, dtype=torch.bfloat16).cuda()
    if a.aux_coef is not None:
        model.config.router_aux_loss_coef = a.aux_coef
        if hasattr(model, "router_aux_loss_coef"):
            model.router_aux_loss_coef = a.aux_coef
    coef = float(getattr(model, "router_aux_loss_coef", model.config.router_aux_loss_coef))
    print(f"config: experts={model.config.num_experts} topk={model.config.num_experts_per_tok} "
          f"norm_topk_prob={model.config.norm_topk_prob} aux_coef={coef} "
          f"layers={model.config.num_hidden_layers}", flush=True)

    router_params = []
    for name, p in model.named_parameters():
        p.requires_grad = ("mlp.gate.weight" in name)
        if p.requires_grad:
            router_params.append((name, p))
    print(f"trainable router tensors={len(router_params)} params="
          f"{sum(p.numel() for _, p in router_params):,}", flush=True)
    model.train()
    opt = torch.optim.AdamW([p for _, p in router_params], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)

    seen_groups = collections.Counter()
    loss_hist = collections.deque(maxlen=50)
    lm_hist = collections.deque(maxlen=50)
    aux_hist = collections.deque(maxlen=50)
    usage_hist = collections.deque(maxlen=50)
    rng = random.Random(a.seed)
    order = list(range(len(examples)))
    pos = 0
    t0 = time.time()

    out_dir = pathlib.Path(a.out)
    router_dir = pathlib.Path(a.router_dir) if a.router_dir else out_dir.parent
    router_dir.mkdir(parents=True, exist_ok=True)
    history_path = pathlib.Path(a.history) if a.history else router_dir / "router_history.jsonl"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    hist_f = history_path.open("a", encoding="utf-8")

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

    last_stats = None
    for step in range(1, a.steps + 1):
        batch = next_batch()
        maxlen = max(len(x[0]) for x in batch)
        input_ids = torch.zeros((len(batch), maxlen), dtype=torch.long)
        labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        lengths, groups = [], []
        for bi, (ids, lab, g) in enumerate(batch):
            L = len(ids)
            input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
            labels[bi, :L] = torch.tensor(lab, dtype=torch.long)
            attn[bi, :L] = 1
            lengths.append(L)
            groups.append(g)
            seen_groups[g] += 1
        input_ids, labels, attn = input_ids.cuda(), labels.cuda(), attn.cuda()
        lr = lr_at(step, a.steps, a.warmup, a.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attn, labels=labels,
                    output_router_logits=True, use_cache=False)
        loss = out.loss
        aux_val = float(out.aux_loss.detach())
        lm_loss = float(loss.detach()) - coef * aux_val
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in router_params], 1.0)
        opt.step()
        loss_hist.append(float(loss.detach()))
        lm_hist.append(lm_loss)
        aux_hist.append(aux_val)

        do_log = (step % a.log_every == 0) or step == a.steps or step == 1
        if do_log:
            stats = router_stats(out.router_logits, groups, lengths,
                                 model.config.num_experts, model.config.num_experts_per_tok,
                                 bool(model.config.norm_topk_prob))
            last_stats = stats
            rec = {
                "step": step,
                "loss": round(sum(loss_hist) / len(loss_hist), 5),
                "lm_loss": round(sum(lm_hist) / len(lm_hist), 5),
                "aux_loss": round(sum(aux_hist) / len(aux_hist), 5),
                "lr": lr,
                "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                "elapsed_sec": round(time.time() - t0, 1),
                **stats,
            }
            history_path_rec = json.dumps(rec, ensure_ascii=False)
            hist_f.write(history_path_rec + "\n")
            hist_f.flush()
            top_line = " ".join(f"e{i}:{s:.3f}" for i, s in enumerate(stats["topk_share"]))
            prob_line = " ".join(f"e{i}:{s:.3f}" for i, s in enumerate(stats["mean_prob"]))
            grp = []
            for g in ("general", "code_tool", "story", "creative", "reasoning", "english"):
                if g in stats["groups"]:
                    gg = stats["groups"][g]
                    grp.append(f"{g}->e{gg['top_expert']}({gg['top_share']:.2f})")
            print(f"[{time.strftime('%H:%M:%S')}] step {step}/{a.steps} "
                  f"loss {sum(loss_hist)/len(loss_hist):.4f} lm {sum(lm_hist)/len(lm_hist):.4f} "
                  f"aux {sum(aux_hist)/len(aux_hist):.4f} lr {lr:.2e} "
                  f"mem {torch.cuda.max_memory_allocated()/1e9:.1f}G elapsed {time.time()-t0:.0f}s",
                  flush=True)
            print(f"      topk_share {top_line} | CV {stats['load_cv']:.3f} "
                  f"ratio {stats['load_max_min_ratio']:.2f} dead {stats['dead_experts_lt1pct']}",
                  flush=True)
            print(f"      mean_prob  {prob_line}", flush=True)
            print(f"      group top  {' '.join(grp)}", flush=True)

        if a.save_every and step % a.save_every == 0 and step != a.steps:
            snap = router_dir / f"router_weights_step{step}.pt"
            torch.save({n: p.detach().cpu() for n, p in router_params}, snap)
            print(f"      saved {snap}", flush=True)

    hist_f.close()
    print("saving final model", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    import shutil
    shutil.copyfile(a.tok, out_dir / "tokenizer.json")
    (out_dir / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 4096,
        "eos_token": "<|eos|>", "pad_token": "<|pad|>", "bos_token": "<|pad|>",
        "clean_up_tokenization_spaces": False}, ensure_ascii=False, indent=1), encoding="utf-8")
    torch.save({n: p.detach().cpu() for n, p in router_params}, router_dir / "router_weights_final.pt")
    meta = {
        "steps": a.steps, "batch": a.batch, "seq": a.seq, "lr": a.lr, "warmup": a.warmup,
        "seed": a.seed, "aux_coef": coef, "examples": len(examples),
        "groups_seen": dict(seen_groups),
        "final_loss": sum(loss_hist) / len(loss_hist) if loss_hist else None,
        "final_lm": sum(lm_hist) / len(lm_hist) if lm_hist else None,
        "final_aux": sum(aux_hist) / len(aux_hist) if aux_hist else None,
        "final_router_stats": last_stats,
        "elapsed_sec": round(time.time() - t0, 1),
        "history": str(history_path),
        "init": a.init,
    }
    (router_dir / "router_train.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", json.dumps({k: meta[k] for k in ("steps", "batch", "seq", "lr", "examples",
                                                    "final_loss", "final_lm", "final_aux",
                                                    "elapsed_sec")}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
