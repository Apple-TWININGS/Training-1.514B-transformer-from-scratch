# -*- coding: utf-8 -*-
"""Hunyuan-0.5B 代码维度重判（R1 式：等它写完 thinking，抽取 <answer> 再执行判分）。

原 610 跑的时候 max_new=256，0.5B 在 <think> 里就被截断，25 道代码题一道都没吐出 <answer>，
所以之前 code=0/25 是**判分预算的锅**，不是模型不会。这里用 max_new=2048 + chat 模板重跑。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/root/repo")
from research.bench_judge import judge_item  # noqa: E402

MODEL = "/root/autodl-tmp/models/Hunyuan-0.5B-Instruct"
BENCH = "/root/repo/docs/bench/bench300-v3-1123.json"
OUT = "/root/autodl-tmp/eval/hunyuan_code_rejudge.jsonl"


def extract_answer(text: str) -> str:
    m = re.search(r"<answer>(.*?)</answer>", text, re.S)
    if m:
        return m.group(1).strip()
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def main() -> int:
    d = json.loads(pathlib.Path(BENCH).read_text(encoding="utf-8"))
    items = d["items"] if isinstance(d, dict) else d
    code = [it for it in items if str(it.get("dim")) == "code"]
    print(f"code 题 {len(code)}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    n_ok = 0
    out = pathlib.Path(OUT)
    with out.open("w", encoding="utf-8") as f:
        for i, it in enumerate(code):
            msgs = [{"role": "user", "content": str(it.get("q"))}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                gen = model.generate(**ids, max_new_tokens=2048, do_sample=False)
            raw = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            ans = extract_answer(raw)
            v = judge_item(it, ans)
            ok = bool(v.get("ok"))
            n_ok += ok
            f.write(json.dumps({"qid": it.get("id"), "q": it.get("q"), "raw": raw,
                                "answer": ans, "ok": ok, "why": v.get("why")}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i+1}/{len(code)}] qid={it.get('id')} ok={ok} {str(v.get('why'))[:60]}", flush=True)
    print(f"代码维度：{n_ok}/{len(code)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
