#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""给 051 上训出来的臂做「会不会说话」的快速探针。

用户 2026-10-31：「A线你试一个看吧 不会说话A线就放弃吧 救不了 之前好像也救过」
所以先别管指标，先回答三个问题：
    1. 会不会回答（而不是复读同一个短语 / 直接输出空白）；
    2. 会不会在句末停（有没有 EOS）；
    3. 认不认「陈深」这个身份（人设有没有被 SFT 带出来）。

判据（都可解释）
    eos_rate   生成到 EOS 停止的比例 —— 0% 说明它不会停，是复读机的典型症状
    rep4       4-gram 重复率（%）：同一 4-gram 在输出里反复出现
    len_med    输出 token 数中位（含 prompt 后的新 token）
    抽 6 题原文给人看

用法
----
    python ops/train/_chat_probe_051.py --ckpt /root/autodl-tmp/ckpt_arms/arm5.pt
"""
from __future__ import annotations

import argparse
import pathlib
import statistics
import sys

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1

PROMPTS = [
    "问：你是谁？\n答：",
    "问：北京豆汁什么味道？\n答：",
    "问：用一句话介绍清华。\n答：",
    "问：写一个 Python 函数，判断一个数是不是素数。\n答：",
    "问：我考砸了，很难受。\n答：",
    "问：帮我查一下明天北京的天气，用 JSON 回答。\n答：",
]


def build(path: pathlib.Path) -> GPT500:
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
        n_head = int(cfg.get("heads") or wq.shape[0] // 64)
        cfg["heads"] = n_head
        cfg["kv_heads"] = max(1, int(round(n_head * wk.shape[0] / max(wq.shape[1], 1))))
    fc = m.get("blocks.0.mlp.fc.weight")
    if fc is not None:
        cfg["hidden"] = int(fc.shape[0])
    #: ⚠️ legacy 栈的 `wpe` 行数（M500L 是 4096）决定 max_seq；
    #: 写死 2048 会 `size mismatch for wpe.weight`（2026-10-31 03:36 实测）。
    wpe = m.get("wpe.weight")
    max_seq = int(wpe.shape[0]) if wpe is not None else 2048
    cfg.setdefault("arch", "modern" if wpe is None else "legacy")
    cfg.setdefault("tie", False)
    model = GPT500(
        vocab=int(cfg["vocab"]), d=int(cfg["d"]), n_layer=int(cfg["layers"]),
        n_head=int(cfg["heads"]), n_kv=int(cfg["kv_heads"]), hidden=int(cfg["hidden"]),
        max_seq=max_seq, modern=str(cfg["arch"]) == "modern", tie=bool(cfg.get("tie", False)),
    )
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    head = ck.get("head")
    if isinstance(head, dict):
        sd.update({k: v.float() for k, v in head.items() if torch.is_tensor(v)})
    model.load_state_dict(sd, strict=False)
    return model


def rep4(txt: str) -> float:
    toks = txt.split()
    if len(toks) < 8:
        return 0.0
    grams = [" ".join(toks[i:i + 4]) for i in range(len(toks) - 3)]
    return 100.0 * (1 - len(set(grams)) / len(grams)) if grams else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.0)  # 小模型别用高温采样，长尾全是标点
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--eos-prefix", action="store_true", default=True,
                    help="prompt 前加 EOS（预训练语料/网页的喂法）")
    ap.add_argument("--no-eos-prefix", dest="eos_prefix", action="store_false")
    args = ap.parse_args()

    from tokenizers import Tokenizer  # noqa: PLC0415
    tk = Tokenizer.from_file(TOK)
    model = build(pathlib.Path(args.ckpt)).cuda().eval()
    print(f"== {pathlib.Path(args.ckpt).name} ==", flush=True)

    lens, reps, eos_hits = [], [], 0
    for p in PROMPTS:
        ids = ([EOS] if args.eos_prefix else []) + tk.encode(p).ids
        x = torch.tensor([ids], device="cuda")
        out_ids, stopped = [], False
        with torch.no_grad():
            for _ in range(args.max_new):
                logits = model(x[:, -2048:])[:, -1, :].float()
                #: ⚠️ 这里原来写的是 `logits[0, EOS] += 2.0`，**会把 EOS 强行抬高 2 个 logit**，
                #: 于是每个问题都立刻停在 0–8 个 token，看起来像"模型不会说话"。
                #: 2026-10-31 07:05 查出来：那是探针自己的 bug，不是模型的锅。默认不加偏置。
                if args.temp <= 0:
                    nxt = int(logits.argmax(-1))
                else:
                    v, _ = torch.topk(logits[0] / args.temp, min(args.top_k, logits.size(-1)))
                    probs = torch.softmax(v, -1)
                    nxt = int(torch.multinomial(probs, 1))
                if nxt == EOS:
                    stopped = True
                    break
                out_ids.append(nxt)
                x = torch.cat([x, torch.tensor([[nxt]], device="cuda")], dim=1)
        text = tk.decode(out_ids, skip_special_tokens=True) if out_ids else "(空)"
        lens.append(len(out_ids))
        reps.append(rep4(text))
        eos_hits += int(stopped)
        print(f"\nQ: {p.strip()}")
        print(f"A({len(out_ids)}tok, stop={stopped}): {text[:220]}")
    print(f"\n== 汇总 ==  eos_rate {eos_hits}/{len(PROMPTS)} · "
          f"rep4 均值 {statistics.mean(reps):.1f}% · 输出中位 {statistics.median(lens):.0f} tok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
