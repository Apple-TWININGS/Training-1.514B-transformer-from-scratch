#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the 610 board on a plain Qwen3-MoE HF directory.

V30/V31 used separate wrappers; this one simply loads a Qwen3MoeForCausalLM
checkpoint (e.g. the router directory produced by _train_moe_router_v23.py)
and reuses the V31 greedy decoding used for the earlier MoE board runs.

Usage:
  python ops/eval/_moe_board_run.py \
      --ckpt /root/autodl-tmp/moe_v45_soup6/router \
      --out /root/autodl-tmp/eval/board/v45_soup6_610v3en.jsonl \
      --bench-version v3en
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
EOS = 1


def build(ckpt_path):
    from transformers import Qwen3MoeForCausalLM
    model = Qwen3MoeForCausalLM.from_pretrained(
        str(ckpt_path), dtype=torch.bfloat16).cuda().eval()
    # Optional inference-only top-k override (diagnostic; the checkpoint keeps
    # its trained config). Used for the V45 top-1 ablation.
    top_k = int(os.environ.get("MOE_TOP_K", "0") or 0)
    if top_k:
        old = getattr(model.config, "num_experts_per_tok", None)
        model.config.num_experts_per_tok = top_k
        print(f"[moe_board_run] num_experts_per_tok {old} -> {top_k}", flush=True)
    return model


@torch.no_grad()
def gen(model, tok: Tokenizer, prompt: str, max_new: int = 256, ban: int = 3) -> str:
    ids = tok.encode(prompt).ids
    out = list(ids)
    dev = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    past = None
    recent = {}
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x
        o = model(cur, past_key_values=past, use_cache=True)
        logits = o.logits[0, -1].float()
        past = o.past_key_values
        if len(out) >= ban - 1:
            pre = tuple(out[-(ban - 1):])
            for b in recent.get(pre, ()):
                logits[b] = -float("inf")
        nxt = int(logits.argmax())
        if len(out) >= ban - 1:
            recent.setdefault(pre, set()).add(nxt)
        out.append(nxt)
        if nxt == EOS:
            break
        x = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(out[len(ids):])


def main() -> int:
    spec = importlib.util.spec_from_file_location("board610", ROOT / "ops/eval/_board610_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ev.build = build
    mod.ev.gen = gen
    sys.argv = ["_board610_run.py"] + sys.argv[1:]
    return mod.main()


if __name__ == "__main__":
    raise SystemExit(main())
