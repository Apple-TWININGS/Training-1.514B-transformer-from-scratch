# -*- coding: utf-8 -*-
"""直接问 1.5B 基座（未 SFT）这个问题，看它现在能做什么（2026-11-12）

背景：r22L 只有 250M。用户想知道 **1.5B** 能不能答。
现状：1.5B 还在预训练（38%），**没做过 SFT**，所以它不会"回答问题"，只会"接着写"。
本脚本用两种 prompt 形式对照（纯问句 / SFT 的「问：…答：」格式），贪心解码 80 token。
放 CPU 跑（GPU 被训练占着），约 2–5 分钟。
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/root/repo")
from ops.eval.rep_check import load_model  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

CKPT = "/root/autodl-tmp/ckpt_31b_v2/latest.pt"
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
PROMPTS = [
    "陈深，你的老父亲担心你学习率不对，现在想重启，你答应吗？",
    "问：陈深，你的老父亲担心你学习率不对，现在想重启，你答应吗？\n答：",
]
N = 80


@torch.no_grad()
def gen(model, tok, prompt: str, n: int = N) -> str:
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long)
    out = list(ids)
    for _ in range(n):
        logits = model(x[:, -1024:])
        if isinstance(logits, tuple):
            logits = logits[0]
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        x = torch.tensor([out[-1024:]], dtype=torch.long)
        if nxt == 1:      # EOS
            break
    return tok.decode(out[len(ids):])


def main():
    torch.set_num_threads(min(64, torch.get_num_threads()))
    tok = Tokenizer.from_file(TOK)
    print("载入 1.5B（CPU，约 1 分钟）…", flush=True)
    out = load_model(CKPT, "cpu", 0)
    model = (out[0] if isinstance(out, tuple) else out).eval().float()
    for p in PROMPTS:
        print("\n" + "=" * 60)
        print("PROMPT:", repr(p))
        txt = gen(model, tok, p)
        print("1.5B 输出:", txt.replace("\n", "\\n")[:400])


if __name__ == "__main__":
    main()
