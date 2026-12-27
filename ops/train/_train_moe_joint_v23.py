#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Low-LR partial joint fine-tune for the 6-expert V23 MoE (single A800).

Full joint training of a 6.47B MoE (all params + AdamW states + activations)
does not fit in 80GB, so this trainer unfreezes a controlled subset:
  * every router's ``mlp.gate.weight`` (at --router-lr);
  * optionally all attention projections + QK-norm (--unfreeze-attn);
  * optionally the last N transformer layers (attention + expert MLPs + norms)
    via --unfreeze-last-layers N.

Everything else (token embedding, other layers' experts/attention/norms) stays
frozen. It re-uses the V23 router mix, the LM loss on answer tokens and the
aux load-balancing loss (config coefficient, 0.02 for V23). Router use is
monitored exactly like ``_train_moe_router_v23.py``.

Examples (002):
    # conservative: router + all attention + last 2 layers, lr 1e-6 / router 1e-4
    python ops/train/_train_moe_joint_v23.py \
        --init <CKPT_DIR>/moe_v23/router \
        --data <CKPT_DIR>/sft_v20_extra/router_mix_v23.jsonl \
        --tok <CKPT_DIR>/tokenizer65k/tokenizer.json \
        --out <CKPT_DIR>/moe_v23/joint \
        --router-dir <CKPT_DIR>/moe_v23 \
        --unfreeze-attn --unfreeze-last-layers 2 \
        --lr 1e-6 --router-lr 1e-4 --batch 1 --seq 2048 --steps 1000
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import re
import time

import torch


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    if step <= warmup:
        return base * max(step, 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1.0 + math.cos(math.pi * t))


def router_stats(router_logits, groups, lengths, num_experts: int, top_k: int,
                 norm_topk_prob: bool) -> dict:
    """Aggregate router use over all layers and valid (non-padding) tokens."""
    E, k = num_experts, top_k
    B = len(groups)
    group_tok: collections.Counter = collections.Counter()
    for g, L in zip(groups, lengths):
        group_tok[g] += int(L)
    n_tokens = sum(int(x) for x in lengths)
    sum_prob = torch.zeros(E, dtype=torch.float64)
    sum_sel = torch.zeros(E, dtype=torch.float64)
    sum_w = torch.zeros(E, dtype=torch.float64)
    group_prob: dict[str, torch.Tensor] = {}
    group_sel: dict[str, torch.Tensor] = {}
    group_w: dict[str, torch.Tensor] = {}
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
        w = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-9) if norm_topk_prob else vals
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
    denom = max(1, n_tokens * n_layers)
    mean_prob = sum_prob / denom
    sel_share = sum_sel / max(1e-9, denom * k)
    weight_share = sum_w / denom
    mean = float(sel_share.mean())
    cv = float(sel_share.std(unbiased=False) / mean) if mean > 0 else 0.0
    out = {
        "n_layers": n_layers,
        "n_tokens_valid": n_tokens,
        "mean_prob": [round(float(x), 5) for x in mean_prob],
        "topk_share": [round(float(x), 5) for x in sel_share],
        "topk_weight_share": [round(float(x), 5) for x in weight_share],
        "load_cv": round(cv, 5),
        "load_max_min_ratio": round(float(sel_share.max() / sel_share.min().clamp_min(1e-9)), 3),
        "dead_experts_lt1pct": int((sel_share < 0.01).sum().item()),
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
    ap.add_argument("--router-dir", default="", help="directory for router snapshots/meta")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-6, help="lr for unfrozen attention/last layers")
    ap.add_argument("--router-lr", type=float, default=1e-4, help="lr for mlp.gate.weight")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=0, help="full-model snapshot interval (0=off)")
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--unfreeze-attn", action="store_true", help="train all attention projections + QK-norm")
    ap.add_argument("--unfreeze-last-layers", type=int, default=2,
                    help="train all parameters of the last N layers (0=off)")
    ap.add_argument("--aux-coef", type=float, default=None)
    ap.add_argument("--history", default="")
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
    n_layer = int(model.config.num_hidden_layers)
    last_start = n_layer - a.unfreeze_last_layers if a.unfreeze_last_layers > 0 else n_layer
    layer_re = re.compile(r"model\.layers\.(\d+)\.")
    router_params, other_params = [], []
    seen_names = []
    for name, p in model.named_parameters():
        is_router = "mlp.gate.weight" in name
        m = layer_re.search(name)
        li = int(m.group(1)) if m else -1
        is_last = li >= last_start
        is_attn = "self_attn." in name
        train = is_router or is_last or (a.unfreeze_attn and is_attn)
        p.requires_grad = bool(train)
        if train:
            (router_params if is_router else other_params).append((name, p))
            if is_router or len(seen_names) < 12:
                seen_names.append(name)
    print(f"config: experts={model.config.num_experts} topk={model.config.num_experts_per_tok} "
          f"aux={coef} layers={n_layer} last_start={last_start}", flush=True)
    print(f"trainable: router_tensors={len(router_params)} params={sum(p.numel() for _, p in router_params):,} | "
          f"other_tensors={len(other_params)} params={sum(p.numel() for _, p in other_params):,} | "
          f"total={sum(p.numel() for _, p in router_params) + sum(p.numel() for _, p in other_params):,} "
          f"/ {sum(p.numel() for p in model.parameters()):,}", flush=True)
    print("sample trainable names:", seen_names[:12], flush=True)
    if not router_params and not other_params:
        raise SystemExit("nothing is trainable; check --unfreeze flags")

    groups = []
    if other_params:
        groups.append({"params": [p for _, p in other_params], "lr": a.lr, "base_lr": a.lr})
    if router_params:
        groups.append({"params": [p for _, p in router_params], "lr": a.router_lr, "base_lr": a.router_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    all_trainable = [p for _, p in router_params] + [p for _, p in other_params]
    model.train()

    rng = random.Random(a.seed)
    order = list(range(len(examples)))
    pos = 0
    t0 = time.time()
    out_dir = pathlib.Path(a.out)
    router_dir = pathlib.Path(a.router_dir) if a.router_dir else out_dir.parent
    router_dir.mkdir(parents=True, exist_ok=True)
    history_path = pathlib.Path(a.history) if a.history else router_dir / "joint_history.jsonl"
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

    loss_hist = collections.deque(maxlen=50)
    lm_hist = collections.deque(maxlen=50)
    aux_hist = collections.deque(maxlen=50)
    last_stats = None
    for step in range(1, a.steps + 1):
        batch = next_batch()
        maxlen = max(len(x[0]) for x in batch)
        input_ids = torch.zeros((len(batch), maxlen), dtype=torch.long)
        labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
        lengths, groups_names = [], []
        for bi, (ids, lab, g) in enumerate(batch):
            L = len(ids)
            input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
            labels[bi, :L] = torch.tensor(lab, dtype=torch.long)
            attn[bi, :L] = 1
            lengths.append(L)
            groups_names.append(g)
        input_ids, labels, attn = input_ids.cuda(), labels.cuda(), attn.cuda()
        factor = min(1.0, step / max(1, a.warmup)) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step / a.steps)))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * factor
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attn, labels=labels,
                    output_router_logits=True, use_cache=False)
        loss = out.loss
        aux_val = float(out.aux_loss.detach())
        lm_loss = float(loss.detach()) - coef * aux_val
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        loss_hist.append(float(loss.detach()))
        lm_hist.append(lm_loss)
        aux_hist.append(aux_val)
        if step % a.log_every == 0 or step == a.steps or step == 1:
            stats = router_stats(out.router_logits, groups_names, lengths,
                                 model.config.num_experts, model.config.num_experts_per_tok,
                                 bool(model.config.norm_topk_prob))
            last_stats = stats
            rec = {"step": step, "loss": round(sum(loss_hist) / len(loss_hist), 5),
                   "lm_loss": round(sum(lm_hist) / len(lm_hist), 5),
                   "aux_loss": round(sum(aux_hist) / len(aux_hist), 5),
                   "lr_router": groups[-1]["lr"] if router_params else 0.0,
                   "lr_other": groups[0]["lr"] if other_params else 0.0,
                   "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                   "elapsed_sec": round(time.time() - t0, 1), **stats}
            hist_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            hist_f.flush()
            print(f"[{time.strftime('%H:%M:%S')}] step {step}/{a.steps} loss {sum(loss_hist)/len(loss_hist):.4f} "
                  f"lm {sum(lm_hist)/len(lm_hist):.4f} aux {sum(aux_hist)/len(aux_hist):.4f} "
                  f"lr_r {rec['lr_router']:.2e} lr_o {rec['lr_other']:.2e} "
                  f"mem {torch.cuda.max_memory_allocated()/1e9:.1f}G elapsed {time.time()-t0:.0f}s", flush=True)
            print("      topk_share " + " ".join(f"e{i}:{s:.3f}" for i, s in enumerate(stats["topk_share"]))
                  + f" | CV {stats['load_cv']:.3f} dead {stats['dead_experts_lt1pct']}", flush=True)
        if a.save_every and step % a.save_every == 0 and step != a.steps:
            snap = pathlib.Path(str(out_dir) + f".step{step}")
            snap.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(snap), safe_serialization=True)
            import shutil
            shutil.copyfile(a.tok, snap / "tokenizer.json")
            (snap / "tokenizer_config.json").write_text(json.dumps({
                "tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 4096,
                "eos_token": "<|eos|>", "pad_token": "<|pad|>", "bos_token": "<|pad|>",
                "clean_up_tokenization_spaces": False}, ensure_ascii=False, indent=1), encoding="utf-8")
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
    torch.save({n: p.detach().cpu() for n, p in router_params}, router_dir / "joint_router_weights_final.pt")
    meta = {
        "init": a.init, "steps": a.steps, "batch": a.batch, "seq": a.seq,
        "lr": a.lr, "router_lr": a.router_lr, "warmup": a.warmup,
        "weight_decay": a.weight_decay, "seed": a.seed, "aux_coef": coef,
        "unfreeze_attn": bool(a.unfreeze_attn), "unfreeze_last_layers": a.unfreeze_last_layers,
        "last_start": int(last_start), "examples": len(examples),
        "trainable_router_params": sum(p.numel() for _, p in router_params),
        "trainable_other_params": sum(p.numel() for _, p in other_params),
        "final_loss": sum(loss_hist) / len(loss_hist) if loss_hist else None,
        "final_lm": sum(lm_hist) / len(lm_hist) if lm_hist else None,
        "final_aux": sum(aux_hist) / len(aux_hist) if aux_hist else None,
        "final_router_stats": last_stats,
        "elapsed_sec": round(time.time() - t0, 1),
        "history": str(history_path),
    }
    (router_dir / "joint_train.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", json.dumps({k: meta[k] for k in ("steps", "batch", "seq", "lr", "router_lr",
                                                    "unfreeze_attn", "unfreeze_last_layers",
                                                    "final_loss", "final_lm", "elapsed_sec")},
                              ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
