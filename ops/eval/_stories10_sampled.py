#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate the 10 V44d story titles with nucleus sampling + repetition penalty.

This is a story-side decoding change (the 610/v7probe comparisons stay greedy):
temperature 0.8, top_p 0.92, repetition_penalty 1.1 over the last 128 generated
tokens, ban-4.  A sample that hits EOS immediately is retried with a new seed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import time

import torch
from tokenizers import Tokenizer

REPO = pathlib.Path(__file__).resolve().parents[2]
ITEMS = [
    {"title": "楼下的猫", "kind": "sft", "type": "short"},
    {"title": "深夜书店杀人事件", "kind": "sft", "type": "novel"},
    {"title": "保研前夜", "kind": "sft", "type": "story60"},
    {"title": "雾港来信", "kind": "sft", "type": "novel"},
    {"title": "修不好的收音机", "kind": "sft", "type": "short200"},
    {"title": "会下雪的六月", "kind": "new", "type": "short"},
    {"title": "没有影子的人", "kind": "new", "type": "short"},
    {"title": "凌晨四点的便利店", "kind": "new", "type": "short"},
    {"title": "只在雨天出现的邮差", "kind": "new", "type": "short"},
    {"title": "外婆的蓝布伞", "kind": "new", "type": "short"},
]


def base_prompt(title: str, typ: str) -> str:
    return f"写一篇完整的故事，标题：《{title}》。\n类型：{typ}。"


@torch.no_grad()
def gen_sample(model, tok, prompt: str, max_new: int = 1200, ban: int = 4,
               temperature: float = 0.8, top_p: float = 0.92,
               repetition_penalty: float = 1.1, seed: int = 0) -> str:
    torch.manual_seed(seed)
    ids = tok.encode(prompt).ids
    out = list(ids)
    dev = next(model.parameters()).device
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    past = None
    recent: dict[tuple, set] = {}
    for _ in range(max_new):
        cur = x[:, -1:] if past is not None else x
        o = model(cur, past, use_cache=True)
        if isinstance(o, tuple) and len(o) == 2 and o[1] is not None:
            logits, past = o
        else:
            logits, past = (o[0] if isinstance(o, tuple) else o), None
        nt = logits[0, -1].float().clone()
        gen_ids = out[len(ids):]
        if gen_ids and repetition_penalty != 1.0:
            for t in set(gen_ids[-128:]):
                if 0 <= t < nt.shape[0]:
                    nt[t] = nt[t] / repetition_penalty if nt[t] > 0 else nt[t] * repetition_penalty
        if len(out) >= ban - 1:
            pre = tuple(out[-(ban - 1):])
            for b in recent.get(pre, ()):
                nt[b] = -float("inf")
        nt = nt / temperature
        probs = torch.softmax(nt, dim=-1)
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        mask = cum > top_p
        mask[0] = False
        sorted_p[mask] = 0.0
        sorted_p = sorted_p / sorted_p.sum()
        pick = int(torch.multinomial(sorted_p, 1).item())
        nxt = int(sorted_idx[pick].item())
        if len(out) >= ban - 1:
            recent.setdefault(tuple(out[-(ban - 1):]), set()).add(nxt)
        out.append(nxt)
        if nxt == 1:
            break
        x = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(out[len(ids):]).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="v44d_10stories_sampled")
    ap.add_argument("--max-new", type=int, default=1200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--ban", type=int, default=4)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    tok = Tokenizer.from_file(ev.TOK)
    model = ev.build(a.ckpt)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w", encoding="utf-8") as f:
        for i, it in enumerate(ITEMS, 1):
            prompt = base_prompt(it["title"], it["type"])
            ans = ""
            seed = 20261230 + i * 37
            for attempt in range(3):
                ans = gen_sample(model, tok, prompt, max_new=a.max_new, ban=a.ban,
                                 temperature=a.temperature, top_p=a.top_p,
                                 repetition_penalty=a.repetition_penalty, seed=seed + attempt * 101)
                if len(ans.strip()) >= 20:
                    break
            rec = {"id": i, "title": it["title"], "kind": it["kind"], "type": it["type"],
                   "prompt": prompt, "story": ans, "chars": len(ans),
                   "decoding": {"greedy": False, "temperature": a.temperature, "top_p": a.top_p,
                                "repetition_penalty": a.repetition_penalty, "ban": a.ban,
                                "max_new": a.max_new}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i:2d} 《{it['title']}》 {len(ans)} chars", flush=True)
    print(f"done in {time.time()-t0:.1f}s -> {out}", flush=True)
    del model
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
