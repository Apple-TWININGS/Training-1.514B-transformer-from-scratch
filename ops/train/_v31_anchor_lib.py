#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V31a: shared-anchor + top-1 residual MoE on top of a Qwen3-MoE V30 checkpoint.

The V30 model has 6 full-width MLP experts in every layer (router order:
sft102, V29, V27-2x, V25, V21_codetool, V21_story).  V30 showed the best
single MLP transplant was V29 (610-v2 329); mixing all six with top-2 lost
21 points.  This module keeps the V29 expert *always on* as an anchor and lets
one routed expert add a residual:

    mlp(x) = anchor(x) + sigmoid(h(x) @ w_g + b_g) * sum_j p_j(x) * expert_j(x)

with j restricted to the five non-anchor experts and p = softmax over those
five (top-1 selection; p_j is the gate weight).  The anchor bias starts at
`sigmoid(-2) ~= 0.12`, so the initial model is close to the V29-MLP anchor
rather than a random mixture.  Only the router rows and the per-layer residual
gate are trainable in S1a; attention and all expert MLPs stay frozen.

This is the shared-expert idea of DeepSeekMoE in miniature, with the OLMoE
caveat that shared experts are not universally helpful: it is an experiment,
not an assumption.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

ANCHOR_INDEX = 1  # e1 = V29 MLP in the V30 expert order (see V30 report)
_ROUTE_TEMPERATURE = 1.0


def _anchored_forward(self, hidden_states):
    bsz, seq, dim = hidden_states.shape
    x = hidden_states.reshape(-1, dim)
    logits = F.linear(x, self.gate.weight)  # (N, E)
    anchor = int(getattr(self, "anchor_index", ANCHOR_INDEX))
    masked = logits.clone()
    masked[:, anchor] = -1e9
    probs = torch.softmax(masked.float() / _ROUTE_TEMPERATURE, dim=-1)
    top_p, top_idx = probs.topk(1, dim=-1)
    top_p = top_p.to(logits.dtype)

    # always-on anchor MLP (weight 1)
    aidx = torch.full((x.shape[0], 1), anchor, dtype=torch.long, device=x.device)
    aw = torch.ones((x.shape[0], 1), dtype=logits.dtype, device=x.device)
    anchor_out = self.experts(x, aidx, aw)

    if getattr(self, "anchor_only", False):
        return anchor_out.reshape(bsz, seq, dim)

    rg = self.residual_gate
    z = (x.float() @ rg[:dim].float() + rg[dim].float())
    g = torch.sigmoid(z).to(logits.dtype).unsqueeze(-1)

    routed = self.experts(x, top_idx, top_p)
    out = anchor_out + g * routed

    if getattr(self, "monitor", False):
        with torch.no_grad():
            self._last_route = torch.bincount(
                top_idx.view(-1), minlength=self.gate.num_experts).detach()
            self._last_g_mean = g.float().mean().detach()
            self._last_p_mean = top_p.float().mean().detach()
    return out.reshape(bsz, seq, dim)


def patch_moe_class() -> None:
    Qwen3MoeSparseMoeBlock.forward = _anchored_forward


def attach_anchor(model, anchor_index: int = ANCHOR_INDEX, init_bias: float = -2.0,
                  monitor: bool = False, anchor_only: bool = False):
    """Attach per-layer anchor attributes + residual_gate to a loaded Qwen3-MoE."""
    blocks = []
    for layer in model.model.layers:
        block = layer.mlp
        if not hasattr(block, "experts") or not hasattr(block, "gate"):
            continue
        block.anchor_index = int(anchor_index)
        block.monitor = bool(monitor)
        block.anchor_only = bool(anchor_only)
        if not hasattr(block, "residual_gate"):
            d = block.gate.weight.shape[1]
            rg = nn.Parameter(torch.zeros(d + 1, dtype=block.gate.weight.dtype,
                                          device=block.gate.weight.device))
            with torch.no_grad():
                rg[-1] = float(init_bias)
            block.register_parameter("residual_gate", rg)
        blocks.append(block)
    if not blocks:
        raise RuntimeError("no MoE blocks found in model.model.layers")
    return blocks


def load_v31_model(v30_dir: str, router_file: str | None = None, anchor_only: bool = False,
                   init_bias: float = -2.0, monitor: bool = False, device: str = "cuda",
                   dtype=torch.bfloat16):
    from transformers import Qwen3MoeForCausalLM
    patch_moe_class()
    model = Qwen3MoeForCausalLM.from_pretrained(v30_dir, dtype=dtype)
    attach_anchor(model, init_bias=init_bias, monitor=monitor, anchor_only=anchor_only)
    if router_file:
        obj = torch.load(router_file, map_location="cpu", weights_only=False)
        state = obj["state"] if isinstance(obj, dict) and "state" in obj else obj
        missing = model.load_state_dict(state, strict=False)
        extra_missing = [k for k in missing.missing_keys
                         if "residual_gate" not in k and "mlp.gate.weight" not in k]
        if extra_missing:
            print(f"[v31] warning: unexpected missing keys: {extra_missing[:3]}", flush=True)
    model.to(device)
    return model


def collect_router_stats(model, n_experts: int = 6):
    counts = None
    gs, ps = [], []
    for layer in model.model.layers:
        b = layer.mlp
        if not hasattr(b, "_last_route"):
            continue
        c = b._last_route.detach().float().cpu()
        counts = c if counts is None else counts + c
        gs.append(float(b._last_g_mean))
        ps.append(float(b._last_p_mean))
    if counts is None:
        return None
    total = max(1.0, float(counts.sum()))
    share = (counts / total).tolist()
    return {"route_share": [round(x, 4) for x in share],
            "mean_g": round(sum(gs) / max(1, len(gs)), 4),
            "mean_p": round(sum(ps) / max(1, len(ps)), 4),
            "n_layers": len(gs)}
