# -*- coding: utf-8 -*-
"""Weight diff between two 1.5B checkpoints (handles prefixed training-state ckpts).

Training-state checkpoints (e.g. ckpt_a3/latest.pt) store model keys as
``module._orig_mod.blocks...``; this strips compile/DDP prefixes before
comparing.  Reports MLP / attention / other group rel-L2, max-abs and how many
tensors changed.

Usage: python _weight_diff_v24.py A.pt B.pt --out diff.json
"""
from __future__ import annotations

import argparse
import json
import re

import torch

PREF = ("module._orig_mod.", "module.", "_orig_mod.")
MLP_RE = re.compile(r"^blocks\.\d+\.mlp\.(?:w1|w2|w3)\.weight$")


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = d["model"] if "model" in d else d
    out = {}
    for k, v in m.items():
        if not torch.is_tensor(v):
            continue
        for p in PREF:
            if k.startswith(p):
                k = k[len(p):]
                break
        out[k] = v
    return out


def group_of(k: str) -> str:
    if MLP_RE.match(k):
        return "mlp"
    if ".attn." in k:
        return "attn"
    if "tok_emb" in k or k.startswith("head.") or k == "head.weight":
        return "embed"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    x, y = load(a.a), load(a.b)
    keys = sorted(set(x) & set(y))
    stats = {g: {"num": 0, "changed": 0, "d2": 0.0, "a2": 0.0, "max": 0.0}
             for g in ("mlp", "attn", "embed", "other")}
    missing = 0
    for k in keys:
        xa, ya = x[k], y[k]
        if xa.shape != ya.shape:
            missing += 1
            continue
        d = ya.float() - xa.float()
        g = stats[group_of(k)]
        g["num"] += 1
        g["changed"] += int(bool((d.abs() > 1e-8).any()))
        g["d2"] += float(d.pow(2).sum())
        g["a2"] += float(xa.float().pow(2).sum())
        g["max"] = max(g["max"], float(d.abs().max()))
    out = {"a": a.a, "b": a.b, "common_tensors": len(keys), "shape_mismatch": missing,
           "groups": {}}
    for name, g in stats.items():
        out["groups"][name] = {
            "tensors": g["num"], "changed_tensors": g["changed"],
            "rel_l2": (g["d2"] / g["a2"]) ** 0.5 if g["a2"] else 0.0,
            "max_abs": g["max"],
        }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if a.out:
        open(a.out, "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
