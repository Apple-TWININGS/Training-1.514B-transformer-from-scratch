# -*- coding: utf-8 -*-
"""外部 HF 模型 610 生成（2026-11-26，只生成不判分）。

协议与历史外部评测一致：提示 `问：{q}\\n答：`，greedy，上限取题目的 max_tok（≤256），
分卷 v3 285 + tool 125 + supp 200 = 610。只落盘原始答案，判分在本地用 judge_v5 与
DeepSeek 语义重判两套口径完成。

用法（010/14655）：
  /root/miniconda3/bin/python /root/repo/ops/eval/_gen610_hf.py \
      --model /root/autodl-tmp/models/MiniCPM5-1B --out /root/autodl-tmp/eval/minicpm5_610_raw.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path("/root/repo")
BENCH = [("v3", ROOT / "docs/bench/bench300-v3-1123.json"),
         ("tool", ROOT / "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json"),
         ("supp", ROOT / "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chat-template", action="store_true")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                 device_map="cuda", trust_remote_code=True).eval()
    items = []
    for suite, p in BENCH:
        for it in json.loads(p.read_text(encoding="utf-8")):
            if suite == "v3" and it.get("dim") == "agent":
                continue
            items.append((suite, it))
    if a.limit:
        items = items[: a.limit]
    print(f"模型 {a.model} | 题目 {len(items)}", flush=True)
    out, t0 = [], time.time()
    for k, (suite, it) in enumerate(items, 1):
        if a.chat_template:
            try:
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": it["q"]}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": it["q"]}], tokenize=False,
                    add_generation_prompt=True)
        else:
            prompt = f"问：{it['q']}\n答："
        ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
        n_new = max(8, min(int(it.get("max_tok") or a.max_new), a.max_new))
        with torch.inference_mode():
            gen = model.generate(ids, max_new_tokens=n_new, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.eos_token_id or 0)
        text = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True).strip()
        out.append({"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"), "text": text})
        if k % 50 == 0:
            print(f"  {k}/{len(items)}  {time.time()-t0:.0f}s", flush=True)
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"写出 {p} · {len(out)} 条 · {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
