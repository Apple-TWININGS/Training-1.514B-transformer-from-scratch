# -*- coding: utf-8 -*-
"""TIES 合并（trim 小幅度 + 符号选举），用于两个 SFT ckpt 的参数冲突治理。

用法：
  python ops/eval/_ties_merge.py --ckpts a.pt b.pt --weights 0.7,0.3 --trim 0.2 --out soup.pt
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import torch

STRIP = ("module._orig_mod.", "module.", "_orig_mod.")


def strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for pref in STRIP:
            if k.startswith(pref):
                k = k[len(pref):]
                changed = True
    return k


def ties_tensor(ts: list[torch.Tensor], ws: list[float], trim: float) -> torch.Tensor:
    if ts[0].is_floating_point() is False:
        return ts[0].clone()
    orig_shape, orig_dtype = ts[0].shape, ts[0].dtype
    flat = [t.float().reshape(-1) for t in ts]
    k = max(1, int(flat[0].numel() * (1.0 - trim)))
    masks = []
    sign_sum = torch.zeros_like(flat[0])
    for w, v in zip(ws, flat):
        thr = v.abs().kthvalue(k).values if v.numel() > k else None
        keep = v.abs() >= thr if thr is not None else torch.ones_like(v, dtype=torch.bool)
        masks.append(keep)
        sign_sum += w * torch.sign(v) * keep
    elected = torch.sign(sign_sum)
    num = torch.zeros_like(flat[0])
    den = torch.zeros_like(flat[0])
    for w, v, keep in zip(ws, flat, masks):
        m = keep & (torch.sign(v) == elected)
        num += w * v * m
        den += w * m
    out = num / den.clamp_min(1e-8)
    return out.reshape(orig_shape).to(orig_dtype)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--trim", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ws = [float(x) for x in a.weights.split(",")]
    assert len(ws) == len(a.ckpts), "weights/ckpts 数量不一致"
    cks = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.ckpts]
    sds = [{strip(k): v for k, v in ck["model"].items()} for ck in cks]
    keys = list(sds[0].keys())
    print(f"TIES：{len(keys)} 个张量 · trim={a.trim} · weights={ws}", flush=True)
    merged = {}
    for i, k in enumerate(keys):
        parts = [sd[k] for sd in sds]
        if k not in sds[-1] or any(p.shape != parts[0].shape for p in parts):
            merged[k] = parts[0]
            continue
        merged[k] = ties_tensor(parts, ws, a.trim)
        if (i + 1) % 60 == 0:
            print(f"  {i+1}/{len(keys)}", flush=True)
    ck0 = cks[0]
    out = {"model": merged, "head": ck0.get("head"), "meta": ck0.get("meta") or {}}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"saved {a.out} ({pathlib.Path(a.out).stat().st_size/1e9:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
