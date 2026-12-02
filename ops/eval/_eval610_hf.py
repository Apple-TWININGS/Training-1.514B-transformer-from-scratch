# -*- coding: utf-8 -*-
"""Run the 610 board on an arbitrary HF causal LM (e.g. Puro-2B-Base).

The prompt uses the model's chat template when available, else the raw QA format.
Output: one JSONL row per item: {"suite","qid","dim","q","text"}.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH = {
    "v3": "/root/autodl-tmp/bench/bench300-v3.json",
    "tool": "/root/autodl-tmp/bench/tool_125.json",
    "supp": "/root/autodl-tmp/bench/supp_200.json",
}


def load_items(path, drop_dims=()):
    d = json.load(open(path, encoding="utf-8"))
    items = d if isinstance(d, list) else (d.get("items") or d.get("questions") or [])
    return [it for it in items if (it.get("q") or it.get("prompt")) and it.get("dim") not in drop_dims]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-mode", default="chat", choices=["chat", "raw"])
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    kwargs = dict(device_map="cuda", trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, **kwargs)
    model.eval()
    plan = [("v3", load_items(BENCH["v3"], drop_dims=("agent",))),
            ("tool", load_items(BENCH["tool"])),
            ("supp", load_items(BENCH["supp"]))]
    rows = []
    t0 = time.time()
    for suite, items in plan:
        for i, it in enumerate(items, 1):
            q = it.get("q") or it.get("prompt")
            if a.prompt_mode == "chat" and getattr(tok, "chat_template", None):
                msgs = [{"role": "user", "content": q}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                msgs = None
                text = f"问：{q}\n答："
            ids = tok(text, return_tensors="pt").to("cuda")
            max_new = min(int(it.get("max_tok") or 256), 256)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                                     pad_token_id=tok.eos_token_id or 0)
            gen = out[0][ids["input_ids"].shape[1]:]
            ans = tok.decode(gen, skip_special_tokens=True)
            rows.append({"suite": suite, "qid": it.get("id") or i, "dim": it.get("dim"),
                         "q": q, "text": ans})
            if i % 50 == 0:
                print(f"[{suite}] {i}/{len(items)} · {i/(time.time()-t0):.2f} 题/s", flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("saved", a.out, "rows", len(rows), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
