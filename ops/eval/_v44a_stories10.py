#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate 10 stories from V44a: 5 SFT-style titles + 5 new titles."""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=2000)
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
            prompt = f"写一篇完整的故事，标题：《{it['title']}》。\n类型：{it['type']}。"
            ans = ev.gen(model, tok, prompt, max_new=a.max_new, ban=3)
            rec = {"id": i, "title": it["title"], "kind": it["kind"], "type": it["type"],
                   "prompt": prompt, "story": ans, "chars": len(ans)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{i:2d} {it['kind']:3s} 《{it['title']}》 {len(ans)} chars", flush=True)
    print(f"done in {time.time()-t0:.1f}s -> {out}", flush=True)
    del model
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
