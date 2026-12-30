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

import math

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
    # DeepSeek-V3-style aux-free routing bias: it affects only top-k *selection*,
    # never the gating value/weight (top_p is still taken from the unbiased probs).
    sel = masked.float()
    rb = getattr(self, "routing_bias", None)
    if rb is not None:
        sel = sel + rb.float().unsqueeze(0)
    top_idx = sel.topk(1, dim=-1).indices
    top_p = probs.gather(-1, top_idx).to(logits.dtype)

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
            p = probs.float()
            self._last_gate_entropy = (-(p.clamp_min(1e-12).log() * p).sum(-1).mean()).detach()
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
        if not hasattr(block, "routing_bias"):
            # float32 buffer; initialized at zero so V31a checkpoints behave exactly
            # as before. V31b updates this buffer outside the optimizer.
            block.register_buffer("routing_bias", torch.zeros(
                block.gate.weight.shape[0], dtype=torch.float32,
                device=block.gate.weight.device))
        blocks.append(block)
    if not blocks:
        raise RuntimeError("no MoE blocks found in model.model.layers")
    return blocks


def load_v31_model(v30_dir: str, router_file: str | None = None,
                   anchor_index: int = ANCHOR_INDEX, anchor_only: bool = False,
                   init_bias: float = -2.0, monitor: bool = False, device: str = "cuda",
                   dtype=torch.bfloat16):
    from transformers import Qwen3MoeForCausalLM
    patch_moe_class()
    model = Qwen3MoeForCausalLM.from_pretrained(v30_dir, dtype=dtype)
    attach_anchor(model, anchor_index=anchor_index, init_bias=init_bias,
                  monitor=monitor, anchor_only=anchor_only)
    if router_file:
        obj = torch.load(router_file, map_location="cpu", weights_only=False)
        state = obj["state"] if isinstance(obj, dict) and "state" in obj else obj
        missing = model.load_state_dict(state, strict=False)
        extra_missing = [k for k in missing.missing_keys
                         if "residual_gate" not in k and "mlp.gate.weight" not in k
                         and "routing_bias" not in k]
        if extra_missing:
            print(f"[v31] warning: unexpected missing keys: {extra_missing[:3]}", flush=True)
    model.to(device)
    return model


@torch.no_grad()
def update_routing_bias(model, gamma: float) -> None:
    """DeepSeek-V3-style bias update: overloaded experts get lower bias, underloaded higher.

    The bias is used only for top-1 selection and is never differentiated through.
    The target for the K routed experts is 1/K (the always-on anchor is excluded).
    """
    for layer in model.model.layers:
        b = layer.mlp
        if not hasattr(b, "routing_bias") or not hasattr(b, "_last_route"):
            continue
        anchor = int(getattr(b, "anchor_index", ANCHOR_INDEX))
        counts = b._last_route.detach().float()
        mask = torch.ones_like(counts)
        mask[anchor] = 0.0
        routed = counts * mask
        total = routed.sum()
        k = int(counts.numel() - 1)
        if k <= 0 or float(total) <= 0.0:
            continue
        share = routed / total
        delta = torch.sign((1.0 / k) - share) * float(gamma)
        delta[anchor] = 0.0
        b.routing_bias.add_(delta.to(device=b.routing_bias.device, dtype=b.routing_bias.dtype))


def collect_router_stats(model, n_experts: int = 6):
    counts = None
    gs, ps = [], []
    gate_ent, load_ent, cvs, maxmins = [], [], [], []
    bias_vals: list[float] = []
    for layer in model.model.layers:
        b = layer.mlp
        if not hasattr(b, "_last_route"):
            continue
        c = b._last_route.detach().float().cpu()
        counts = c if counts is None else counts + c
        gs.append(float(b._last_g_mean))
        ps.append(float(b._last_p_mean))
        if hasattr(b, "_last_gate_entropy"):
            gate_ent.append(float(b._last_gate_entropy))
        anchor = int(getattr(b, "anchor_index", ANCHOR_INDEX))
        routed = c.clone()
        routed[anchor] = 0.0
        rt = routed.sum()
        if float(rt) > 0.0:
            share = routed / rt
            nz = share[share > 0]
            load_ent.append(float(-(nz * nz.log()).sum()))
            cvs.append(float(share.std() / share.mean()))
            maxmins.append(float(nz.max() / nz.min()))
        rb = getattr(b, "routing_bias", None)
        if rb is not None:
            bv = rb.detach().float().cpu()
            keep = torch.ones_like(bv, dtype=torch.bool)
            keep[anchor] = False
            bias_vals.extend(bv[keep].tolist())
    if counts is None:
        return None
    total = max(1.0, float(counts.sum()))
    share = (counts / total).tolist()
    anchor = int(getattr(model.model.layers[0].mlp, "anchor_index", ANCHOR_INDEX))
    routed = counts.clone()
    routed[anchor] = 0.0
    rtot = max(1.0, float(routed.sum()))
    routed_share = (routed / rtot).tolist()
    k = max(1, n_experts - 1)
    max_ent = math.log(k) if k > 1 else 1.0
    layer_ent = sum(load_ent) / max(1, len(load_ent))
    gate_ent_mean = sum(gate_ent) / max(1, len(gate_ent))
    dead = sum(1 for i, x in enumerate(routed_share) if i != anchor and x < 0.01)
    bias_abs_mean = sum(abs(x) for x in bias_vals) / max(1, len(bias_vals))
    return {"route_share": [round(x, 4) for x in share],
            "routed_share": [round(x, 4) for x in routed_share],
            "mean_g": round(sum(gs) / max(1, len(gs)), 4),
            "mean_p": round(sum(ps) / max(1, len(ps)), 4),
            "n_layers": len(gs),
            "load_entropy": round(layer_ent, 4),
            "load_entropy_norm": round(layer_ent / max_ent, 4),
            "gate_entropy": round(gate_ent_mean, 4),
            "gate_entropy_norm": round(gate_ent_mean / max_ent, 4),
            "load_cv": round(sum(cvs) / max(1, len(cvs)), 4),
            "max_min": round(max(maxmins), 4) if maxmins else None,
            "dead_count": int(dead),
            "bias_abs_mean": round(bias_abs_mean, 5),
            "bias_max_abs": round(max((abs(x) for x in bias_vals), default=0.0), 4),
            "bias_min": round(min(bias_vals), 4) if bias_vals else 0.0,
            "bias_max": round(max(bias_vals), 4) if bias_vals else 0.0}
