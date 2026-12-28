# -*- coding: utf-8 -*-
"""Router confusion / co-selection analysis for a trained Qwen3-MoE (V30).

Why: the top-2 router of the 6-expert MoE may send the same tokens to two
same-family experts (V29 + V21-codetool for code/tool, V27-2x + V25 for
math) or ignore one of them.  This script measures, per data group:

  * top-1 share and top-2 share of every expert (fraction of token/layer
    decisions in which the expert is the best / in the top-2),
  * the unordered top-2 co-selection pair distribution and its lift over the
    product of the two marginals (lift > 1 means the pair is selected
    together more often than chance, i.e. the two experts are redundant /
    co-firing),
  * mean softmax probability and mean normalised gate weight per expert,
  * mean normalised routing entropy (0 = one expert always, 1 = uniform),
  * per-layer most-selected expert (to see whether specialisation only shows
    up in some layers).

Pure counting helpers (`topk_stats`, `pair_counts`) are kept separate from
the model loop so they can be unit-tested on CPU.

Usage (on 002):
    python ops/eval/_moe_router_confusion.py \
        --ckpt /root/autodl-tmp/moe_v30/router \
        --data /root/autodl-tmp/sft_v20_extra/router_mix_v23.jsonl \
        --out  /root/autodl-tmp/eval/moe_v30/router_confusion.json \
        --per-group 32 --seq 1024

For probe files that use ``q``/``answer`` instead of ``prompt``/``answer``
the prompt is ``问：{q}\\n答：`` (same as the 610 board / probe eval) and the
group comes from ``--group-field`` (default: ``group``, falling back to
``subject``).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import sys

import torch

EOS_IGNORE = None


def load_model(path: str):
    from transformers import Qwen3MoeForCausalLM

    return Qwen3MoeForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()


def row_text(r: dict) -> str:
    if "prompt" in r:
        return str(r.get("prompt", "")) + str(r.get("answer", ""))
    return f"问：{r.get('q', '')}\n答：{r.get('answer', '')}"


def topk_stats(probs: torch.Tensor, k: int, norm_topk: bool = True) -> dict:
    """Per-call router statistics for one ``[T, E]`` softmax-probability tensor.

    Returns tensors so the caller can accumulate across layers:
      top1:  bincount of argmax                    [E]
      top2:  bincount of all top-k indices         [E]
      wsum:  sum of normalised gate weights        [E]
      pairs: bincount of unordered top-k pairs     [E*E] (i*E+j, i<=j)
      probsum: sum of softmax probabilities        [E]
      ent:   sum of normalised entropy             scalar
      ntok:  number of tokens
    """
    E = probs.shape[-1]
    topv, topi = torch.topk(probs, k, dim=-1)
    if norm_topk:
        topv = topv / topv.sum(-1, keepdim=True).clamp_min(1e-12)
    n = probs.shape[0]
    top1 = torch.bincount(topi[:, 0], minlength=E)
    top2 = torch.bincount(topi.reshape(-1), minlength=E)
    wsum = torch.zeros(E, dtype=torch.float64, device=probs.device)
    wsum.scatter_add_(0, topi.reshape(-1), topv.reshape(-1).double())
    pairs = torch.zeros(E * E, dtype=torch.long, device=probs.device)
    if k == 2:
        a, b = topi[:, 0], topi[:, 1]
        lo = torch.minimum(a, b)
        hi = torch.maximum(a, b)
        pairs = torch.bincount(lo * E + hi, minlength=E * E)
    elif k > 2:
        for row in topi.tolist():
            idx = sorted(row[:k])
            for i in range(len(idx)):
                for j in range(i + 1, len(idx)):
                    pairs[idx[i] * E + idx[j]] += 1
    p = probs.clamp_min(1e-12)
    ent = float((-(p * p.log()).sum(-1) / math.log(E)).sum())
    return {
        "top1": top1,
        "top2": top2,
        "wsum": wsum,
        "pairs": pairs,
        "probsum": probs.sum(0).double(),
        "ent": ent,
        "ntok": int(n),
    }


def pair_counts(pairs: torch.Tensor, E: int) -> dict[str, int]:
    """Turn the ``E*E`` pair bincount into ``{'i+j': count}`` for i < j."""
    out: dict[str, int] = {}
    arr = pairs.tolist()
    for i in range(E):
        for j in range(i + 1, E):
            c = int(arr[i * E + j])
            if c:
                out[f"{i}+{j}"] = c
    return out


def summarize_group(acc: dict, E: int, k: int, layers: int) -> dict:
    """Build the JSON-friendly summary from accumulated tensors."""
    n = max(1, int(acc["ntok"]))
    top1 = acc["top1"] / n
    top2 = acc["top2"] / max(1, n * k)
    probsum = acc["probsum"] / n
    pairs = pair_counts(acc["pairs"], E)
    ptotal = max(1, sum(pairs.values()))
    out_pairs = []
    for key, c in sorted(pairs.items(), key=lambda kv: -kv[1]):
        i, j = (int(x) for x in key.split("+"))
        share = c / ptotal
        lift = share / max(1e-12, float(top2[i] * top2[j]))
        out_pairs.append({"pair": key, "share": round(share, 4), "lift": round(lift, 3)})
    return {
        "n_tokens": int(acc["ntok"]),
        "n_layers": int(acc["n_layers"]),
        "top1_share": {str(e): round(float(top1[e]), 4) for e in range(E)},
        "top2_share": {str(e): round(float(top2[e]), 4) for e in range(E)},
        "mean_prob": {str(e): round(float(probsum[e]), 4) for e in range(E)},
        "gate_weight_share": {
            str(e): round(float(acc["wsum"][e] / max(1e-12, acc["wsum"].sum())), 4)
            for e in range(E)
        },
        "mean_gate_weight_when_selected": {
            str(e): round(
                float(acc["wsum"][e] / max(1, int(acc["top2"][e].item()))), 4
            )
            for e in range(E)
        },
        "pairs": out_pairs,
        "entropy_norm": round(acc["ent"] / n, 4),
        "layer_top1": acc["layer_top1"],
        "layer_top1_share": acc["layer_top1_share"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group-field", default="group")
    ap.add_argument("--per-group", type=int, default=32)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261228)
    a = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.tok)
    rows = [json.loads(l) for l in pathlib.Path(a.data).open(encoding="utf-8") if l.strip()]
    by: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        g = r.get(a.group_field) or r.get("subject") or "all"
        by[str(g)].append(r)

    model = load_model(a.ckpt)
    E = int(model.config.num_experts)
    k = int(model.config.num_experts_per_tok)
    norm_topk = bool(getattr(model.config, "norm_topk_prob", True))
    rng = random.Random(a.seed)
    result = {
        "ckpt": a.ckpt,
        "data": a.data,
        "num_experts": E,
        "top_k": k,
        "norm_topk_prob": norm_topk,
        "groups": {},
    }
    for g, rs in sorted(by.items()):
        rng.shuffle(rs)
        sel = rs[: a.per_group]
        acc = {
            "ntok": 0,
            "n_layers": 0,
            "top1": torch.zeros(E, dtype=torch.long),
            "top2": torch.zeros(E, dtype=torch.long),
            "wsum": torch.zeros(E, dtype=torch.float64),
            "pairs": torch.zeros(E * E, dtype=torch.long),
            "probsum": torch.zeros(E, dtype=torch.float64),
            "ent": 0.0,
            "layer_top1": [],
            "layer_top1_share": [],
        }
        per_layer: list[collections.Counter] = []
        used = 0
        for r in sel:
            ids = tok.encode(row_text(r)).ids[: a.seq]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids], dtype=torch.long, device="cuda")
            with torch.no_grad():
                out = model(x, output_router_logits=True, use_cache=False)
            used += 1
            L = len(out.router_logits)
            acc["n_layers"] = L
            while len(per_layer) < L:
                per_layer.append(collections.Counter())
            for li, rl in enumerate(out.router_logits):
                pr = torch.softmax(rl.float(), dim=-1)
                st = topk_stats(pr, k, norm_topk)
                acc["ntok"] += st["ntok"]
                acc["top1"] += st["top1"].cpu()
                acc["top2"] += st["top2"].cpu()
                acc["wsum"] += st["wsum"].cpu()
                acc["pairs"] += st["pairs"].cpu()
                acc["probsum"] += st["probsum"].cpu()
                acc["ent"] += st["ent"]
                c = st["top1"]
                for e in range(E):
                    per_layer[li][e] += int(c[e].item())
            del out
        if not acc["ntok"]:
            continue
        for li, c in enumerate(per_layer):
            tot = sum(c.values()) or 1
            best, cnt = c.most_common(1)[0]
            acc["layer_top1"].append(int(best))
            acc["layer_top1_share"].append(round(cnt / tot, 4))
        res = summarize_group(acc, E, k, acc["n_layers"])
        res["n_examples"] = used
        result["groups"][g] = res
        top_pairs = ", ".join(f"{p['pair']}:{p['share']:.2f}(x{p['lift']:.2f})" for p in res["pairs"][:4])
        print(
            f"{g}: ex={used} tok={res['n_tokens']} top2="
            + " ".join(f"e{e}:{res['top2_share'][str(e)]:.2f}" for e in range(E))
            + f" | pairs {top_pairs}",
            flush=True,
        )

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
