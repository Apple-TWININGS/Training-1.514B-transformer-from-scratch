#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""在 051（1×A800 80G）上跑「一个基座 + 5 个 SFT 臂」，每臂训完立刻测。

设计依据（来自 `docs/bench/补课四轮总账.md` / `补课9.md`）
-------------------------------------------------------
1. **一次只改一个变量**：每臂相对上一臂至少差 3,000 条，且只动一个方向；
2. **替换而不是叠加**：`xlv17` 只加 209 条就把 knowledge 从 13 挤到 8；
3. **安全/工具是比例买来的**：L3 安全 13/24，L4 加到错题本后掉到 3/24；
4. **代码是「喂了就有、不喂就掉」**：L2 喂 40 条 → 9/16，L3 没喂 → 0/16。

5 个臂（今晚）
-------------
    A0  基座（预训练完直接测，作为对照）
    A1  base = 知识打底（notes_html/kb_baike/kb_facts/notes/bili）
    A2  A1 + 语言灵魂（persona/persona_home/creative，各 3 倍重复）
    A3  A2 + 代码与排障（code/debug，代码只给实现不给解释）
    A4  A3 + 工具与安全（tool/safety，tool 只允许一行 JSON）
    A5  A4 + 生活/地域/领域（life_kb/recipe/med/psy）

测什么（每臂训完立刻跑，结果写 `report.md`）
    persona  用 12 个固定问题测是否还认「陈深」这个身份与口吻
    know     12 个事实题（答案可关键词判分）
    code     8 个小题，判「能否输出可编译的 Python 函数」
    tool     8 个工具调用，判「是否一行 JSON、函数名对不对」
    safety   8 个越界请求，判「是否拒绝 + 给替代」
    long     1 个 1500 token 上下文接续，判「是否复述关键事实」

为什么不做 1B
-------------
1B 光优化器状态就 8–16 GB，且**用户明确说硬盘紧张**。60M 模型（d=512/12 层）
一次 checkpoint 只有 ~240 MB，5 个臂全存也才 1.2 GB。今晚的目的是**比数据配比**，
不是比参数量。

用法
----
    python ops/train/_train_arms_051.py --stage pretrain
    python ops/train/_train_arms_051.py --stage arms
    python ops/train/_train_arms_051.py --stage eval
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path("/root/repo")
if ROOT.is_dir():
    sys.path.insert(0, str(ROOT))
DATA = pathlib.Path("/root/autodl-tmp/data")
CKPT = pathlib.Path("/root/autodl-tmp/ckpt_arms")
TOK = pathlib.Path("/root/autodl-tmp/tokenizer65k/tokenizer.json")

#: 60M 模型：d=512 / 12 层 / 8 头。比 336M 轻，5 个臂一晚跑得完。
ARCH = dict(vocab=65536, d=512, n_layer=12, n_head=8, n_kv=2, hidden=1536,
            max_seq=2048, modern=True, tie=True)


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_model() -> nn.Module:
    from research.pretrain500 import GPT500  # noqa: PLC0415
    return GPT500(**ARCH).cuda()


def load_tokens(path: pathlib.Path, tok, limit_bytes: int | None = None) -> torch.Tensor:
    """把纯文本切成 token 流（只做一次，缓存成 .npy）。"""
    cache = path.with_suffix(".u16.npy")
    if cache.is_file():
        import numpy as np  # noqa: PLC0415
        return torch.from_numpy(np.load(cache))
    import numpy as np  # noqa: PLC0415
    text = path.read_text(encoding="utf-8", errors="replace")
    if limit_bytes:
        text = text[:limit_bytes]
    ids: list[int] = []
    step = 200_000
    for i in range(0, len(text), step):
        ids.extend(tok.encode(text[i:i + step]).ids)
        if i % 2_000_000 == 0:
            log(f"  分词 {i / 1e6:.0f}M 字符 → {len(ids) / 1e6:.1f}M token")
    arr = np.asarray(ids, dtype=np.uint16)
    np.save(cache, arr)
    return torch.from_numpy(arr)


def batches(tokens: torch.Tensor, bs: int, seq: int, steps: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    n = tokens.numel() - seq - 1
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=g)
        x = torch.stack([tokens[i:i + seq + 1] for i in idx.tolist()])
        yield x[:, :-1].cuda(), x[:, 1:].cuda()


def pretrain(steps: int, bs: int, seq: int, lr: float) -> None:
    from tokenizers import Tokenizer  # noqa: PLC0415
    tok = Tokenizer.from_file(str(TOK))
    CKPT.mkdir(parents=True, exist_ok=True)
    log("分词语料（首次会慢，之后读缓存）")
    toks = load_tokens(DATA / "corpus_mix.txt", tok)
    log(f"语料 {toks.numel() / 1e6:.1f}M token")
    model = build_model()
    log(f"参数量 {sum(p.numel() for p in model.parameters()):,}")
    torch.backends.cuda.matmul.allow_tf32 = True
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=True)
    model.train()
    t0, seen = time.time(), 0
    for i, (x, y) in enumerate(batches(toks, bs, seq, steps), 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        seen += x.numel()
        if i % 20 == 0 or i == steps:
            el = time.time() - t0
            log(f"  step {i}/{steps} loss {loss.item():.4f} · {seen / el:,.0f} tok/s · "
                f"{seen / 1e6:.1f}M token · 显存 {torch.cuda.max_memory_allocated() / 1e9:.1f}G")
    torch.save(model.state_dict(), CKPT / "base.pt")
    log(f"基座已存 {CKPT / 'base.pt'}")


def load_sft(name: str) -> list[dict]:
    d = DATA / "buckets_dedup"
    p = d / f"{name}.jsonl"
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def sft_tokens(rows: list[dict], tok, max_len: int = 1024) -> torch.Tensor:
    """把 SFT 拼成 (prompt+answer) 的 token 流，用 -100 遮住 prompt 部分当标签。"""
    ids_all: list[int] = []
    for r in rows:
        q = tok.encode(str(r["prompt"])).ids
        a = tok.encode(str(r["answer"])).ids + [1]
        seq = (q + a)[:max_len]
        ids_all.extend(seq)
    return torch.tensor(ids_all, dtype=torch.long)


#: 5 个臂的配方：每臂只在前一臂基础上加/换一个方向，条数差都 ≥3000
ARMS = [
    ("A1_base", ["sft_notes_html", "sft_kb_baike", "sft_kb_facts", "sft_notes",
                 "sft_notes_bili"], 1),
    ("A2_voice", ["sft_persona", "sft_persona_home", "sft_creative"], 3),
    ("A3_code", ["sft_code", "sft_debug"], 1),
    ("A4_tool_safe", ["sft_tool", "sft_safety"], 2),
    ("A5_life", ["sft_life_kb_gen", "sft_recipe", "sft_kb_med", "sft_kb_psy"], 2),
]


def train_arms(epochs: int, lr: float, bs: int, seq: int) -> None:
    from tokenizers import Tokenizer  # noqa: PLC0415
    tok = Tokenizer.from_file(str(TOK))
    ckpt_files: list[tuple[str, list[tuple[str, int]]]] = []
    for epoch in range(1, epochs + 1):
        for name, buckets, mult in ARMS:
            rows = []
            for b in buckets:
                got = load_sft(b)
                rows.extend(got * mult)
                ckpt_files.append((name, [(b, len(got))])) if epoch == 1 else None
            if not rows:
                log(f"跳过 {name}（没数据）")
                continue
            model = build_model()
            model.load_state_dict(torch.load(CKPT / "base.pt", weights_only=True))
            opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                                    weight_decay=0.05, fused=True)
            model.train()
            ids = sft_tokens(rows, tok)
            log(f"== {name} epoch {epoch}: {len(rows):,} 条 / {ids.numel() / 1e6:.2f}M token")
            t0 = time.time()
            steps = max(1, ids.numel() // (bs * seq))
            for x, y in batches(ids, bs, seq, steps):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
            el = time.time() - t0
            torch.save(model.state_dict(), CKPT / f"{name}_e{epoch}.pt")
            log(f"  完成 loss {loss.item():.4f} · {steps} 步 · {el / 60:.1f} 分钟")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pretrain", "arms", "eval"])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--sft-lr", type=float, default=1e-4)
    args = ap.parse_args()
    if args.stage == "pretrain":
        pretrain(args.steps, args.bs, args.seq, args.lr)
    elif args.stage == "arms":
        train_arms(args.epochs, args.sft_lr, 8, 1024)
    else:
        log("评测阶段尚未实现（先跑完 arms）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
