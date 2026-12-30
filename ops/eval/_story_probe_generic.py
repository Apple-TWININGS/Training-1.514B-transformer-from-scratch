#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Story probes for a custom PyTorch checkpoint (same prompts as V20/V21).

Outputs (in --out-dir):
  <name>_v7probe.jsonl      30 short 0-5 style probes (creative/eq/joke/...)
  longprobe_<name>.jsonl    3 long story prompts, direct prompt
  longprobe_qa_<name>.jsonl 3 long story prompts with the 问/答 wrapper

The generation path is identical to _eval610.build/_eval610.gen and the V21
story probe scripts: greedy, EOS=1, trigram ban.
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
LONG_ITEMS = [
    {"id": "L1", "prompt": "写一篇完整的故事，标题：《雨夜旧书店》。\n类型：short。"},
    {"id": "L2", "prompt": "写一个完整的故事，题目是《失踪的第十二年》，2500 字以内。"},
    {"id": "L3", "prompt": "写一个 1500 字左右的悬疑故事：一个夜班护士发现对面封楼的窗户每晚都亮着灯。"},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--short-file", default="/root/_v7_probe.jsonl")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/eval/story")
    a = ap.parse_args()

    spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    tok = Tokenizer.from_file(ev.TOK)
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    short_items = [json.loads(l) for l in open(a.short_file, encoding="utf-8") if l.strip()]

    print("=== START", a.name, time.strftime("%H:%M:%S"), flush=True)
    model = ev.build(a.ckpt)
    out = out_dir / f"{a.name}_v7probe.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for it in short_items:
            ans = ev.gen(model, tok, f"问：{it['q']}\n答：", max_new=400, ban=3)
            f.write(json.dumps({"dim": it["dim"], "q": it["q"], "a": ans},
                               ensure_ascii=False) + "\n")
    print("  short probe done", time.strftime("%H:%M:%S"), flush=True)

    outl = out_dir / f"longprobe_{a.name}.jsonl"
    with outl.open("w", encoding="utf-8") as f:
        for it in LONG_ITEMS:
            ans = ev.gen(model, tok, it["prompt"], max_new=1500, ban=3)
            f.write(json.dumps({"id": it["id"], "prompt": it["prompt"], "a": ans,
                                "chars": len(ans)}, ensure_ascii=False) + "\n")
            print("   ", it["id"], "chars", len(ans), flush=True)
    print("  long probe done", time.strftime("%H:%M:%S"), flush=True)

    outq = out_dir / f"longprobe_qa_{a.name}.jsonl"
    with outq.open("w", encoding="utf-8") as f:
        for it in LONG_ITEMS:
            ans = ev.gen(model, tok, f"问：{it['prompt']}\n答：", max_new=1500, ban=3)
            f.write(json.dumps({"id": it["id"], "prompt": it["prompt"], "a": ans,
                                "chars": len(ans)}, ensure_ascii=False) + "\n")
            print("   QA", it["id"], "chars", len(ans), flush=True)
    print("=== DONE", a.name, time.strftime("%H:%M:%S"), flush=True)
    del model
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
