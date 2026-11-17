#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""测 1.5B 在本机 CPU 上的载入与生成速度，并给出可选的加速档（2026-11-17）

用法：
  python ops/chat/_bench_1p5b.py --ckpt E:/checkpoints/1p5b/sft_v1.pt --threads 8
  python ops/chat/_bench_1p5b.py --ckpt ... --threads 8 --quantize
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def load(ckpt: str, quantize: bool):
    from research.pretrain500 import GPT500, wrap_cached
    from tokenizers import Tokenizer

    t0 = time.time()
    raw = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    ac = dict((raw.get("meta") or {}).get("arch_cfg") or {})
    if not ac:
        raise SystemExit("这份 ckpt 没有 meta.arch_cfg，本脚本只支持新栈")
    m = GPT500(vocab=int(ac.get("vocab") or 65536), d=int(ac["d"]),
               n_layer=int(ac["layers"]), n_head=int(ac["heads"]),
               n_kv=int(ac["kv_heads"]), hidden=int(ac["hidden"]),
               max_seq=4096, modern=(raw["meta"].get("arch") != "legacy"),
               tie=bool(ac["tie"]))
    m.load_state_dict(raw["model"], strict=False)
    m.eval()
    t_load = time.time() - t0

    t0 = time.time()
    if quantize:
        m = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        t_q = time.time() - t0
    else:
        t_q = 0.0
    m = wrap_cached(m)
    tok = Tokenizer.from_file(str(REPO / "tokenizer65k" / "tokenizer.json"))
    return m, tok, t_load, t_q


@torch.no_grad()
def gen(model, tok, prompt: str, n: int = 32):
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long)
    t0 = time.time()
    logits, past = model(x, None)
    first = time.time() - t0
    out = []
    for _ in range(n):
        nxt = int(logits[:, -1, :].float().argmax())
        if nxt in (1, 2):
            break
        out.append(nxt)
        logits, past = model(torch.tensor([[nxt]]), past)
    dt = time.time() - t0
    return len(out), first, dt, tok.decode(out, skip_special_tokens=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--quantize", action="store_true")
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    m, tok, t_load, t_q = load(a.ckpt, a.quantize)
    print(f"threads={a.threads} quantize={a.quantize}")
    print(f"  载入 {t_load:.1f}s" + (f" · 量化 {t_q:.1f}s" if t_q else ""))

    q = "问：用三句话说明什么是机器学习。\n答："
    n_new, first, dt, txt = gen(m, tok, q, a.n)
    tps = n_new / dt if dt > 0 else 0
    print(f"  首 token {first*1000:.0f} ms · 生成 {n_new} token / {dt:.1f}s = {tps:.2f} tok/s")
    print(f"  样例: {txt[:80]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
