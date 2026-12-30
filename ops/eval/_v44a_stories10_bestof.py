#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate sampled candidates for the 10 story titles (V44a).

The single greedy pass had one empty output (保研前夜) and many very short,
repetitive texts.  This script keeps the greedy pass as candidates and adds
two sampled variants per title, plus a type-`short` fallback for the empty
title.  A local LLM judge then scores all candidates and selects one per
title; the delivered Markdown discloses that it is a best-of-N sample, not a
single greedy generation.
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


def guide_prompt(title: str, typ: str) -> str:
    return (base_prompt(title, typ) +
            "\n请从头写起，有具体人物、情节推进、转折和完整结尾，篇幅尽量在800字以上。")


@torch.no_grad()
def gen_sample(model, tok, prompt: str, max_new: int = 1600, ban: int = 4,
               temperature: float = 0.8, top_p: float = 0.92,
               repetition_penalty: float = 1.1, seed: int = 0) -> str:
    """KV-cached sampling with a mild windowed repetition penalty and ban-k."""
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
        # top-p (nucleus) sampling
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
        if nxt == 1:  # EOS
            break
        x = torch.tensor([[nxt]], dtype=torch.long, device=dev)
    return tok.decode(out[len(ids):]).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--greedy", default="/root/autodl-tmp/eval/story/v44a_10stories.jsonl")
    ap.add_argument("--max-new", type=int, default=1600)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    tok = Tokenizer.from_file(ev.TOK)
    model = ev.build(a.ckpt)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    # Keep the original greedy pass (including its empty row; the local judge
    # will show it as 0/none, and selection ignores empty rows).
    if pathlib.Path(a.greedy).is_file():
        for r in (json.loads(l) for l in open(a.greedy, encoding="utf-8") if l.strip()):
            if r.get("story", "").strip():
                records.append({
                    "id": f"{r['id']}_greedy", "item_id": r["id"], "title": r["title"],
                    "kind": r["kind"], "type": r["type"], "variant": "greedy",
                    "prompt": r["prompt"], "story": r["story"], "chars": r.get("chars", len(r["story"])),
                })
    t0 = time.time()
    for it in ITEMS:
        i = ITEMS.index(it) + 1
        variants = [("sample_base", base_prompt(it["title"], it["type"]), 20261230 + i * 17),
                    ("sample_guide", guide_prompt(it["title"], it["type"]), 20261230 + i * 17 + 1)]
        if i == 3:
            variants.append(("sample_guide_short", guide_prompt(it["title"], "short"), 20261230 + i * 17 + 2))
        for variant, prompt, seed in variants:
            ans = ""
            for attempt in range(3):
                ans = gen_sample(model, tok, prompt, max_new=a.max_new, seed=seed + attempt * 101)
                if len(ans.strip()) >= 20:
                    break
            rec = {
                "id": f"{i}_{variant}", "item_id": i, "title": it["title"],
                "kind": it["kind"], "type": it["type"], "variant": variant,
                "prompt": prompt, "story": ans, "chars": len(ans),
            }
            records.append(rec)
            print(f"{i:2d} {variant:18s} 《{it['title']}》 {len(ans)} chars", flush=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(f"done in {time.time()-t0:.1f}s -> {out} ({len(records)} candidates)", flush=True)
    del model
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
