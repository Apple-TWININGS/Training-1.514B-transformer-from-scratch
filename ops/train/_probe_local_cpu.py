#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""本机 CPU 上验一件事：**我们的分词器/加载方式对不对**。

背景
----
盒子上用 `tokenizer65k` + 从 checkpoint 反推的架构跑 S16 / best_arm1，输出全是
`9%6":$`、`$9.` 这种标点噪声。有两种可能：
    A. 管线（分词器映射 / 权重装载）错了 → 任何权重都会吐噪声；
    B. 权重本身是坏的（用户提过 M500L 有个复读版）。
判据：拿**README 里明确有分数的** `M500L_S11`（期末 34.5%）跑同样 6 个问题。
    它要是能说人话 → 管线没问题，是 S16 那份权重的问题；
    它也吐噪声 → 分词器/加载错了，得换 tokenizer。

用法
----
    python ops/train/_probe_local_cpu.py --ckpt checkpoints\\m500l\\M500L_S11.pt --max-new 20
"""
from __future__ import annotations

import argparse
import pathlib

import torch


def build(path: pathlib.Path):
    import sys
    sys.path.insert(0, ".")
    from research.pretrain500 import GPT500  # noqa: PLC0415

    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    meta = ck.get("meta") or {}
    cfg = dict(meta.get("arch_cfg") or {})
    m = ck["model"]
    tok = m.get("tok_emb.weight")
    if tok is not None:
        cfg["vocab"], cfg["d"] = int(tok.shape[0]), int(tok.shape[1])
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    cfg["layers"] = layers or cfg.get("layers", 24)
    wq, wk = m.get("blocks.0.attn.wq.weight"), m.get("blocks.0.attn.wk.weight")
    if wq is not None and wk is not None:
        nh = int(cfg.get("heads") or wq.shape[0] // 64)
        cfg["heads"] = nh
        cfg["kv_heads"] = max(1, int(round(nh * wk.shape[0] / max(wq.shape[1], 1))))
    fc = m.get("blocks.0.mlp.fc.weight")
    if fc is not None:
        cfg["hidden"] = int(fc.shape[0])
    wpe = m.get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else 1024
    modern = wpe is None
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=cfg["layers"],
                   n_head=cfg["heads"], n_kv=cfg["kv_heads"], hidden=cfg["hidden"],
                   max_seq=max_seq, modern=modern, tie=False)
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    head = ck.get("head")
    if isinstance(head, dict):
        sd.update({k: v.float() for k, v in head.items() if torch.is_tensor(v)})
    miss, unexp = model.load_state_dict(sd, strict=False)
    return model.eval(), cfg, len(miss), len(unexp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", default="checkpoints/_sft250m/n336/tokenizer65k/tokenizer.json")
    ap.add_argument("--max-new", type=int, default=20)
    args = ap.parse_args()

    from tokenizers import Tokenizer  # noqa: PLC0415
    tk = Tokenizer.from_file(args.tok)
    v = tk.get_vocab_size()
    print(f"分词器 {args.tok} · vocab {v}")
    model, cfg, nmiss, nunexp = build(pathlib.Path(args.ckpt))
    print(f"模型 cfg={cfg} · 缺失 {nmiss} 多余 {nunexp}")

    for q in ("问：你是谁？\n答：", "问：北京豆汁什么味道？\n答："):
        ids = [1] + tk.encode(q).ids
        x = torch.tensor([ids])
        out = []
        with torch.no_grad():
            for _ in range(args.max_new):
                logits = model(x[:, -1024:])[:, -1, :].float()
                nxt = int(logits.argmax(-1))
                if nxt == 1:
                    break
                out.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]])], 1)
        print(f"Q {q.strip()} -> {len(out)} tok: {tk.decode(out, skip_special_tokens=True)[:120]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
