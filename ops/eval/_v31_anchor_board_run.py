#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the 610-v2/v3 board on the V31a anchor+top-1 residual MoE.

Environment:
  V31_ROUTER=<state.pt>   trained router/residual-gate state (omit for anchor-only)
  V31_ANCHOR_ONLY=1       set residual gate to zero, i.e. V29-MLP anchor baseline

All remaining CLI args are passed to ops/eval/_board610_run.py.
Example:
  V31_ROUTER=/root/autodl-tmp/v31/v31a_router.pt \
    python ops/eval/_v31_anchor_board_run.py --ckpt /root/autodl-tmp/moe_v30/router \
    --out /root/autodl-tmp/eval/board/v31a_610v2.jsonl --bench-version v2
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ops/train"))
from _v31_anchor_lib import load_v31_model  # noqa: E402

EOS = 1


def build(ckpt_path):
    return load_v31_model(
        str(ckpt_path),
        router_file=os.environ.get("V31_ROUTER") or None,
        anchor_index=int(os.environ.get("V31_ANCHOR_INDEX", "1")),
        anchor_only=os.environ.get("V31_ANCHOR_ONLY", "0") == "1",
        monitor=False, device="cuda", dtype=torch.bfloat16)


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
