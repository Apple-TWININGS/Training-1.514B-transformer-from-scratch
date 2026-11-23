# -*- coding: utf-8 -*-
"""把 SFT 的 .pt 从 fp32 转成 bf16（5.7G → ≈3.0G），带一次数值抽检。

为什么可以只转磁盘格式
--------------------
- `ops/serve/mini_chat_server.py` 加载时统一 `v.float()`，bf16 不影响推理；
- `load_state_dict` 会按模型参数的 dtype 拷贝，fp32 模型加载 bf16 权重是安全的（bf16 → fp32 无损）；
- 1.5B 参数 fp32 是 6.05G，实际文件 5.7G；bf16 是 3.02G。

用法（在 021 上跑）
------------------
    python ops/tools/_to_bf16.py --src /root/autodl-tmp/ckpt1p5/sft_v4.pt \
                                --dst /root/autodl-tmp/ckpt1p5/sft_v4.bf16.pt
    python ops/tools/_to_bf16.py --check --src .../sft_v4.pt --dst .../sft_v4.bf16.pt

`--check` 把两份权重都读回 CPU 逐张量比对：形状必须一致，数值差应远小于 bf16 的
相对误差 2^-8 ≈ 0.0039（实测会在 0.001 量级）。
"""
import argparse
import sys

import torch


def load(path):
    #: mmap=True：17G 的 fp32 文件不必整个读进内存，转格式更快、峰值更低。
    return torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)


def payload(ck):
    return ck["model"] if isinstance(ck, dict) and "model" in ck else ck


def convert(src_path, dst_path):
    ck = load(src_path)
    body = payload(ck)
    out = {
        k: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in body.items()
    }
    if isinstance(ck, dict) and "model" in ck:
        ck["model"] = out
        meta = ck.get("meta") or {}
        if isinstance(meta, dict):
            meta = dict(meta)
            meta["dtype"] = "bf16"
            ck["meta"] = meta
        torch.save(ck, str(dst_path))
    else:
        torch.save(out, str(dst_path))
    print(f"✓ {src_path} → {dst_path}")


def check(src_path, dst_path):
    a, b = load(src_path), load(dst_path)
    sa, sb = payload(a), payload(b)
    worst = 0.0
    bad = 0
    for k, v in sa.items():
        if not torch.is_tensor(v):
            continue
        w = sb.get(k)
        if w is None or tuple(w.shape) != tuple(v.shape):
            print(f"  ✗ 形状不符: {k}")
            bad += 1
            continue
        if v.is_floating_point():
            worst = max(worst, float((w.float() - v.float()).abs().max()))
    n = sum(1 for v in sa.values() if torch.is_tensor(v))
    print(f"张量 {n} 个 · 形状不符 {bad} · 最大 |Δ| = {worst:.6f}（bf16 相对误差上限 ≈ 0.0039）")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst")
    ap.add_argument("--check", action="store_true", help="只比对 src 与 dst，不写文件")
    a = ap.parse_args()
    if a.check:
        if not a.dst:
            ap.error("--check 需要 --dst")
        return check(a.src, a.dst)
    if not a.dst:
        ap.error("转换需要 --dst")
    convert(a.src, a.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
