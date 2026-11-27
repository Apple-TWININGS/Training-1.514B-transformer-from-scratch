# -*- coding: utf-8 -*-
"""模型融合（model soup / weight averaging）：把多个同架构 SFT ckpt 按权重平均。

用法：
  python ops/eval/_soup_merge.py --ckpts a.pt b.pt [c.pt] --weights 0.5,0.5 --out merged.pt

只平均浮点张量；整数/非浮点张量取第一个 ckpt 的值；meta 采用第一个 ckpt 的。
评测：python ops/eval/_board610_run.py --ckpt merged.pt --out ...
"""
from __future__ import annotations

import argparse
import pathlib

import torch

STRIP = ("module._orig_mod.", "module.", "_orig_mod.")


def strip(k: str) -> str:
    for p in STRIP:
        if k.startswith(p):
            return k[len(p):]
    return k


def load(path: str) -> tuple[dict, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = {strip(str(k)): v for k, v in ck["model"].items()}
    meta = ck.get("meta") or {}
    if not meta and ck.get("arch"):
        # resume93 这类格式：arch 是 dict，顶层有 vocab
        arch = ck["arch"]
        cfg = dict(arch) if isinstance(arch, dict) else {}
        cfg.setdefault("vocab", int(ck.get("vocab") or 65536))
        meta = {"arch": "modern", "arch_cfg": cfg}
    return sd, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", required=True, help="逗号分隔，如 0.5,0.5")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ws = [float(x) for x in a.weights.split(",")]
    if len(ws) != len(a.ckpts):
        raise SystemExit(f"weights {len(ws)} != ckpts {len(a.ckpts)}")
    s = sum(ws)
    ws = [w / s for w in ws]
    print("merging:", list(zip(a.ckpts, [round(w, 3) for w in ws])), flush=True)

    base_sd, meta = load(a.ckpts[0])
    acc: dict[str, torch.Tensor] = {}
    for name, w in zip(a.ckpts, ws):
        sd, _ = load(name)
        for k, v in sd.items():
            if not torch.is_tensor(v):
                continue
            if not v.is_floating_point():
                if k not in acc:
                    acc[k] = v
                continue
            t = v.to(torch.float32) * w
            acc[k] = t if k not in acc else acc[k] + t
        print(f"  loaded {name} ({len(sd)} tensors)", flush=True)
    out = {}
    for k, v in acc.items():
        ref = base_sd.get(k)
        out[k] = v.to(dtype=ref.dtype if torch.is_tensor(ref) else v.dtype)
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": out, "head": None, "meta": meta}, p)
    print(f"saved {p} ({p.stat().st_size/1e9:.2f} GB, {len(out)} tensors)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
