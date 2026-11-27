# -*- coding: utf-8 -*-
"""TIES v2 合并（在 **任务向量/增量** 上 trim+符号选举，再叠加回 base）。

第一版 bug：直接对绝对权重做 trim，把 base 的 80% 零掉了（模型直接坏）。
正确做法（TIES paper）：Δ_i = θ_i − θ_base，对 Δ 做 trim/符号选举/merge，最后 θ = θ_base + Σ w_i Δ_i。

用法：
  python ops/eval/_ties_merge_v2.py --base base.pt --ckpts a.pt b.pt --weights 0.7,0.3 --trim 0.2 --out soup.pt
"""
from __future__ import annotations

import argparse
import pathlib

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


def load_sd(path: str) -> dict[str, torch.Tensor]:
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return {strip(k): v for k, v in ck["model"].items()}


def ties_delta(deltas: list[torch.Tensor], ws: list[float], trim: float) -> torch.Tensor:
    if not deltas[0].is_floating_point():
        return deltas[0].clone()
    shape, dtype = deltas[0].shape, deltas[0].dtype
    flat = [d.float().reshape(-1) for d in deltas]
    k = max(1, int(flat[0].numel() * (1.0 - trim)))
    keep = []
    sign_sum = torch.zeros_like(flat[0])
    for w, v in zip(ws, flat):
        thr = v.abs().kthvalue(min(k, v.numel())).values
        m = v.abs() >= thr
        keep.append(m)
        sign_sum += w * torch.sign(v) * m
    elected = torch.sign(sign_sum)
    num = torch.zeros_like(flat[0])
    den = torch.zeros_like(flat[0])
    for w, v, m in zip(ws, flat, keep):
        sel = m & (torch.sign(v) == elected)
        num += w * v * sel
        den += w * sel
    out = num / den.clamp_min(1e-8)
    return out.reshape(shape).to(dtype)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--trim", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ws = [float(x) for x in a.weights.split(",")]
    assert len(ws) == len(a.ckpts)
    base = load_sd(a.base)
    arms = [load_sd(p) for p in a.ckpts]
    keys = [k for k in base if all(k in sd for sd in arms)]
    print(f"TIES-v2：{len(keys)} 个张量 · trim={a.trim} · weights={ws}", flush=True)
    merged = {}
    for i, k in enumerate(keys):
        b = base[k]
        if not b.is_floating_point():
            merged[k] = b
            continue
        deltas = [sd[k] - b for sd in arms]
        merged[k] = b + ties_delta(deltas, ws, a.trim)
        if (i + 1) % 80 == 0:
            print(f"  {i+1}/{len(keys)}", flush=True)
    out = {"model": merged, "head": None, "meta": torch.load(a.ckpts[0], map_location="cpu", weights_only=False, mmap=True).get("meta") or {}}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"saved {a.out} ({pathlib.Path(a.out).stat().st_size/1e9:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
