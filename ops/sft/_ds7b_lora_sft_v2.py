# -*- coding: utf-8 -*-
"""陈深-7B LoRA SFT v2 — supports base-7B (plain 问/答 prompt) and chat-7B (User:/Assistant: template).

Usage (chat, on 15553):
  python ops/sft/_ds7b_lora_sft_v2.py --model /root/autodl-tmp/models/ds7b_chat_ms_sd --mode chat \
      --data /root/_ds7b_sft_mix_v2.jsonl --out /root/_ds7b_chat_lora_v2.pt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
BOS, EOS = 100000, 100001


class LoRALinear(nn.Module):
    def __init__(self, lin, r, scale):
        super().__init__()
        self.lin = lin
        self.scale = scale
        self.A = nn.Parameter(torch.randn(r, lin.in_features, device=lin.weight.device, dtype=torch.float32) * 0.01)
        self.B = nn.Parameter(torch.zeros(lin.out_features, r, device=lin.weight.device, dtype=torch.float32))

    def forward(self, x):
        out = self.lin(x)
        return out + (self.scale * (x.float() @ self.A.t() @ self.B.t())).to(out.dtype)


def inject(module, r, scale):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in TARGETS:
            setattr(module, name, LoRALinear(child, r, scale))
        else:
            inject(child, r, scale)


def parse_turns(prompt: str):
    """Flattened 问/答 prompt -> list of ('user'|'assistant', content); last is user."""
    s = prompt.strip()
    msgs = []
    if s.startswith("问："):
        s = s[2:]
        for tail in ("\n答：", "答："):
            if s.endswith(tail):
                s = s[: -len(tail)]
                break
        parts = s.split("\n答：")
        q = parts[0].strip()
        for p in parts[1:]:
            if "\n问：" in p:
                a, q2 = p.split("\n问：", 1)
                msgs.append(("user", q))
                msgs.append(("assistant", a.strip()))
                q = q2.strip()
            else:
                msgs.append(("user", q))
                msgs.append(("assistant", p.strip()))
                q = None
        if q is not None:
            msgs.append(("user", q))
    else:
        for tail in ("\n答：", "答："):
            if s.endswith(tail):
                s = s[: -len(tail)]
                break
        msgs.append(("user", s.strip()))
    return msgs


def chat_ids(tok, msgs, answer, maxlen):
    ids, labels = [BOS], [-100]
    for role, content in msgs[:-1]:
        if role == "user":
            t = tok.encode("User: " + content + "\n\n").ids
            ids += t
            labels += [-100] * len(t)
        else:
            t = tok.encode("Assistant: " + content).ids + [EOS]
            ids += t
            labels += [-100] * len(t)
    t = tok.encode("User: " + msgs[-1][1] + "\n\nAssistant:").ids
    ids += t
    labels += [-100] * len(t)
    a = tok.encode(" " + answer).ids + [EOS]
    ids += a
    labels += a
    if len(ids) > maxlen:
        cut = len(ids) - maxlen
        ids, labels = ids[cut:], labels[cut:]
    return ids, labels


def plain_ids(tok, prompt, answer, maxlen):
    p = tok.encode(prompt).ids
    a = tok.encode(answer).ids + [EOS]
    ids = [BOS] + p + a
    labels = [-100] * (1 + len(p)) + a
    if len(ids) > maxlen:
        cut = len(ids) - maxlen
        ids, labels = ids[cut:], labels[cut:]
    return ids, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/ds7b_chat_ms_sd")
    ap.add_argument("--mode", choices=["chat", "plain"], default="chat")
    ap.add_argument("--data", default="/root/_ds7b_sft_mix_v2.jsonl")
    ap.add_argument("--out", default="/root/_ds7b_chat_lora_v2.pt")
    ap.add_argument("--maxlen", type=int, default=1024)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1, help="梯度累积步数（显存不够时用 bs=4 + accum=2 保持等效 batch 8）")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-first", type=int, default=0, help="debug: only first N rows")
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok = Tokenizer.from_file(a.model + "/tokenizer.json")
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    if a.keep_first:
        rows = rows[: a.keep_first]
    data = []
    for r in rows:
        if a.mode == "chat":
            ids, labels = chat_ids(tok, parse_turns(r["prompt"]), r["answer"], a.maxlen)
        else:
            ids, labels = plain_ids(tok, r["prompt"], r["answer"], a.maxlen)
        data.append({"ids": ids, "labels": labels, "tag": r.get("tag")})
    data.sort(key=lambda x: len(x["ids"]))
    print("rows", len(data), "tokens(after trunc)", sum(len(x["ids"]) for x in data),
          "mode", a.mode, "maxlen", a.maxlen, "r", a.r, "alpha", a.alpha, flush=True)
    print("load model", a.model, flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda",
                                                 low_cpu_mem_usage=True)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    inject(model, a.r, a.alpha / a.r)
    params = [p for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")]
    print("lora params", sum(p.numel() for p in params), flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    batches = [data[i:i + a.bs] for i in range(0, len(data), a.bs)]
    total_steps = a.epochs * math.ceil(len(batches) / a.accum)

    def lr_at(step):
        if step <= a.warmup:
            return a.lr * step / max(1, a.warmup)
        frac = (step - a.warmup) / max(1, total_steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))

    t0 = time.time()
    step = 0
    losses = []
    ntok = 0
    model.train()
    for ep in range(a.epochs):
        random.shuffle(batches)
        opt.zero_grad(set_to_none=True)
        micro = 0
        for bi, b in enumerate(batches):
            mx = max(len(x["ids"]) for x in b)
            ids = torch.full((len(b), mx), EOS, dtype=torch.long, device="cuda")
            lab = torch.full((len(b), mx), -100, dtype=torch.long, device="cuda")
            att = torch.zeros((len(b), mx), dtype=torch.long, device="cuda")
            for i, x in enumerate(b):
                n = len(x["ids"])
                ids[i, :n] = torch.tensor(x["ids"], device="cuda")
                lab[i, :n] = torch.tensor(x["labels"], device="cuda")
                att[i, :n] = 1
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            loss = out.loss
            (loss / a.accum).backward()
            losses.append(float(loss.detach()))
            ntok += int(att.sum())
            micro += 1
            last = bi == len(batches) - 1
            if micro == a.accum or last:
                step += 1
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                micro = 0
                if step % 100 == 0 or step == total_steps:
                    el = time.time() - t0
                    eta = (total_steps - step) * el / step / 60
                    print(f"[{step}/{total_steps}] loss {sum(losses[-100 * a.accum:]) / len(losses[-100 * a.accum:]):.4f} "
                          f"lr {lr_at(step):.2e} {ntok / el:,.0f} tok/s {el / 60:.1f}min eta {eta:.0f}min", flush=True)
    sd = {n: p.detach().float().cpu() for n, p in model.named_parameters()
          if n.endswith(".A") or n.endswith(".B")}
    torch.save({"lora": sd, "R": a.r, "ALPHA": a.alpha, "scale": a.alpha / a.r, "targets": list(TARGETS),
                "steps": step, "tokens": ntok, "lr": a.lr, "maxlen": a.maxlen, "mode": a.mode,
                "base": a.model, "data": a.data}, a.out)
    print("LORA_DONE", step, "tokens", ntok, round(time.time() - t0, 1), "s ->", a.out, flush=True)


if __name__ == "__main__":
    main()
