#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pairwise cosine similarity of task vectors (theta_i - theta_base) for V37.

For full-parameter arms trained from the same base.  High cosine (same sign)
means weight merging is safe but specialist directions are redundant; low or
negative cosine means sign conflicts where TIES might help.

Usage:
  python ops/eval/_delta_cosine.py --base base.pt --ckpts k=arm1.pt f=arm2.pt --out cos.json
"""
from __future__ import annotations

import argparse
import json
import pathlib

import torch

STRIP = ("module._orig_mod.", "module.", "_orig_mod.")


def strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]
                changed = True
    return k


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True, help="name=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tensors", type=int, default=0, help="0 = all float tensors")
    a = ap.parse_args()
    base = {strip(str(k)): v for k, v in torch.load(a.base, map_location="cpu", weights_only=False, mmap=True)["model"].items() if torch.is_tensor(v)}
    names, arms = [], []
    for spec in a.ckpts:
        name, path = spec.split("=", 1)
        sd = {strip(str(k)): v for k, v in torch.load(path, map_location="cpu", weights_only=False, mmap=True)["model"].items() if torch.is_tensor(v)}
        names.append(name); arms.append(sd)
    keys = [k for k in base if base[k].is_floating_point() and all(k in sd for sd in arms)]
    if a.max_tensors:
        keys = keys[: a.max_tensors]
    n = len(arms)
    dot = [[0.0] * n for _ in range(n)]
    norm = [0.0] * n
    for k in keys:
        b = base[k].float().reshape(-1)
        ds = [sd[k].float().reshape(-1) - b for sd in arms]
        for i in range(n):
            norm[i] += float(ds[i].dot(ds[i]))
            for j in range(i, n):
                dot[i][j] += float(ds[i].dot(ds[j]))
    cos = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            aij = dot[min(i, j)][max(i, j)]
            cos[i][j] = round(aij / max(1e-12, (norm[i] * norm[j]) ** 0.5), 4)
    out = {"keys": len(keys), "names": names, "cosine": cos,
           "delta_norm": {names[i]: round(norm[i] ** 0.5, 3) for i in range(n)}}
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
