# -*- coding: utf-8 -*-
"""在 002 上快速试：给几个 prompt 看臂会不会介绍清华。"""
from __future__ import annotations

import importlib.util
import sys

REPO = "/root/repo"
sys.path.insert(0, REPO)
spec = importlib.util.spec_from_file_location("ev", REPO + "/ops/eval/_eval610.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
from tokenizers import Tokenizer  # noqa: E402

TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
PROMPTS = [
    "问：介绍一下清华大学。\n答：",
    "问：清华大学是什么样的学校？请介绍三句。\n答：",
    "问：你是谁？\n答：我是小深，陈深训练的自研 1.5B。\n问：介绍一下清华大学。\n答：",
]
for ckpt in ["/root/autodl-tmp/ckpt_100p/sft_chatfix-mix-b100-lr2.5e-6.pt",
             "/root/autodl-tmp/ckpt_100p/sft_safety-boost-b100-lr1e-6.pt"]:
    print("=" * 20, ckpt)
    model = ev.build(ckpt)
    for p in PROMPTS:
        out = ev.gen(model, TOK, p, max_new=100, ban=4)
        print("PROMPT:", p.replace("\n", " / "))
        print("OUT:", out[:300].replace("\n", " "))
