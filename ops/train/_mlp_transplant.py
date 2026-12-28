#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnostic: transplant an expert's MLP matrices (w1/w2/w3) into a shared backbone.

Used to test whether a full-parameter expert's specialty survives when only its
MLP branches are kept (the prerequisite for a shared-attention per-expert-MLP
MoE).  All attention / embedding / norm weights come from --base; only
blocks.*.mlp.(w1|w2|w3).weight are copied from --expert.

Usage: python _mlp_transplant.py --base ckpt_sft_v102_full.pt --expert expert.pt --out merged.pt
"""
from __future__ import annotations

import argparse
import pathlib
import re

import torch

PREF = ("module._orig_mod.", "module.", "_orig_mod.")
MLP_RE = re.compile(r"(?:^|\.)blocks\.\d+\.mlp\.(?:w1|w2|w3)\.weight$")


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = d["model"] if isinstance(d, dict) and "model" in d else d
    return d, m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--expert", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base_d, base_m = load(a.base)
    _, exp_m = load(a.expert)
    # strip prefixes on both sides for matching
    def strip(k):
        for p in PREF:
            if k.startswith(p):
                return k[len(p):]
        return k
    exp = {strip(k): v for k, v in exp_m.items()}
    new_m = {}
    copied = 0
    for k, v in base_m.items():
        sk = strip(k)
        if MLP_RE.search(sk) and sk in exp:
            new_m[k] = exp[sk].to(v.dtype) if hasattr(exp[sk], "to") else exp[sk]
            copied += 1
        else:
            new_m[k] = v
    out = {"model": new_m, "head": base_d.get("head"), "meta": base_d.get("meta")}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"[transplant] base={pathlib.Path(a.base).name} expert={pathlib.Path(a.expert).name} "
          f"copied_mlp_tensors={copied} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
