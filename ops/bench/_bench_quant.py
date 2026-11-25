# -*- coding: utf-8 -*-
"""1.5B 权重-only 量化的**实测**（不是纸面推算）：bf16 vs int8 vs int4。

测三件事：
  1. 显存/权重体积：state_dict 里 linear 权重的总字节数；
  2. prefill 速度：一次前向 512 token 的 tok/s；
  3. decode 速度：KV-cache 下单步解码的 tok/s（1.5B 这种小模型，decode 是内存带宽瓶颈）。

用法（在 14655 上）：
  python ops/bench/_bench_quant.py --ckpt /root/autodl-tmp/sft_v11v2.pt
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from ops.eval._eval610 import build  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"


def model_weight_bytes(model) -> float:
    """真实权重大小：序列化 state_dict 后量文件字节（量化张量也能被 torch.save 处理）。"""
    import os
    import tempfile
    fd, tmp = tempfile.mkstemp(suffix=".pt", dir="/root/autodl-tmp")
    os.close(fd)
    try:
        torch.save(model.state_dict(), tmp)
        return os.path.getsize(tmp) / 1e6
    finally:
        os.unlink(tmp)


@torch.no_grad()
def bench_prefill(model, bs: int, seq: int = 512, iters: int = 6) -> float:
    x = torch.randint(0, 65000, (bs, seq), device="cuda")
    for _ in range(2):
        model(x)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        model(x)
    torch.cuda.synchronize()
    return bs * seq * iters / (time.time() - t0)


@torch.no_grad()
def bench_decode(model, prompt_len: int = 64, steps: int = 48) -> float:
    x = torch.randint(0, 65000, (1, prompt_len), device="cuda")
    o = model(x, None, use_cache=True)
    past = o[1] if isinstance(o, tuple) else None
    cur = torch.randint(0, 65000, (1, 1), device="cuda")
    for _ in range(3):                      # warmup
        o = model(cur, past, use_cache=True)
        past = o[1] if isinstance(o, tuple) else None
        cur = torch.randint(0, 65000, (1, 1), device="cuda")
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        o = model(cur, past, use_cache=True)
        past = o[1] if isinstance(o, tuple) else None
        cur = torch.randint(0, 65000, (1, 1), device="cuda")
    torch.cuda.synchronize()
    return steps / (time.time() - t0)


def quantize(model, kind: str):
    from torchao.quantization import quantize_
    if kind == "int8":
        from torchao.quantization import Int8WeightOnlyConfig
        quantize_(model, Int8WeightOnlyConfig())
    elif kind == "int8-dyn":
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig
        quantize_(model, Int8DynamicActivationInt8WeightConfig())
    elif kind == "int4":
        from torchao.quantization import Int4WeightOnlyConfig
        quantize_(model, Int4WeightOnlyConfig(group_size=32))
    else:
        raise SystemExit(f"unknown quant {kind}")
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/sft_v11v2.pt")
    ap.add_argument("--out", default="/root/autodl-tmp/eval/quant_bench.json")
    a = ap.parse_args()
    torch.manual_seed(0)
    model = build(a.ckpt)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    results = {}

    def measure(tag: str, model):
        size = model_weight_bytes(model)
        pf1 = bench_prefill(model, 1)
        pf8 = bench_prefill(model, 8)
        dec = bench_decode(model)
        results[tag] = {"weight_mb": round(size, 1), "prefill_bs1": round(pf1),
                        "prefill_bs8": round(pf8), "decode_tok_s": round(dec, 1)}
        print(f"{tag:10s} weights {size:7.1f} MB | prefill bs1 {pf1:8.0f} tok/s | "
              f"bs8 {pf8:8.0f} tok/s | decode {dec:6.1f} tok/s", flush=True)
        torch.cuda.reset_peak_memory_stats()

    # bf16 基线
    m_bf16 = model.to(torch.bfloat16)
    measure("bf16", m_bf16)
    peak_bf16 = torch.cuda.max_memory_allocated() / 1e9

    # int8 权重-only（在 bf16 模型上就地量化）
    for kind in ("int8", "int8-dyn", "int4"):
        try:
            m = build(a.ckpt).to(torch.bfloat16)
            m = quantize(m, kind)
            m.eval()
            measure(kind, m)
            del m
            torch.cuda.empty_cache()
        except Exception as ex:  # noqa: BLE001
            results[kind] = {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}
            print(f"{kind}: FAILED {type(ex).__name__}: {str(ex)[:120]}", flush=True)
            torch.cuda.empty_cache()

    results["peak_gb_bf16"] = round(peak_bf16, 2)
    results["params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 0)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
