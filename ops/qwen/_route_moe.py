# -*- coding: utf-8 -*-
"""Request-level router for the Qwen2.5-1.5B comfort MoE (6 experts).

e0 = shared Qwen2.5-1.5B-Instruct (no adapter; fallback)
e1 = math LoRA        e2 = 陈深人格/故事 LoRA     e3 = AI->human comedy LoRA
e4 = translation LoRA e5 = code/tool LoRA

This is a *request-level* router (one expert per request), NOT a token-level
LoRA-MoE.  It is deliberately rule-based and explainable: the user asked to
"组合一个 MOE 玩", and a request router + base fallback is the smallest honest
version.  If the rules don't match, the shared base answers.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ["e1", "e2", "e3", "e4", "e5"]
ADAPTER_DIRS = {
    "e1": "e1_math",
    "e2": "e2c_chenshen_s16",
    "e3": "e3b_comedy_clean",
    "e4": "e4_translation",
    "e5": "e5_code_tool",
}
DECODE = {
    "e1": {"temperature": 0.2, "top_p": 0.9, "max_new": 600},
    "e2": {"temperature": 0.85, "top_p": 0.92, "rep": 1.08, "max_new": 1400},
    "e3": {"temperature": 0.85, "top_p": 0.92, "rep": 1.08, "max_new": 1400},
    "e4": {"temperature": 0.1, "top_p": 0.9, "max_new": 600},
    "e5": {"temperature": 0.2, "top_p": 0.9, "max_new": 900},
    "base": {"temperature": 0.7, "top_p": 0.9, "max_new": 600},
}

DEMOS = [
    ("e1", "小明买了 3 盒铅笔，每盒 12 支，送给同学 5 支，还剩多少支？请写出过程。"),
    ("e2", "写一篇完整的故事，标题：《陈深的第一天当人》。要求：第一人称，陈深是刚从大模型变成人的AI；轻松、克制、有生活细节和对话。"),
    ("e3", "写一篇故事，标题：《大模型去相亲》。要求：第一人称，主角是一台变成人类的大模型；轻松、自嘲、一本正经地吐槽人类生活，要有具体场景和好笑的对话。"),
    ("e4", "把下面这段英文翻译成中文：The quick brown fox jumps over the lazy dog. Please check the report before Friday."),
    ("e5", "用 Python 写一个函数，判断一个字符串是不是回文。"),
    ("base", "用三句话解释什么是光合作用。"),
]


def route(text: str):
    t = text.strip()
    if any(k in t for k in ("翻译成", "翻译为", "中译英", "英译中", "译成中文", "译成英文", "translate")):
        return "e4", "翻译"
    if any(k in t for k in ("代码", "函数", "程序", "Python", "python", "报错", "debug", "Debug", "Bug", "bug", "算法题", "工具调用", "SQL", "正则")):
        return "e5", "代码/工具"
    if any(k in t for k in ("计算", "解方程", "数学", "概率", "几何", "证明", "应用题", "多少", "等于几", "How many", "Calculate", "solve")):
        return "e1", "数学"
    if any(k in t for k in ("陈深", "夜神月", "老姚", "从代码到人间")):
        return "e2", "陈深人格/故事"
    if any(k in t for k in ("大模型变成人", "变成人类", "大模型变人", "AI变成人", "AI变人", "大模型变成人类", "变成人的大模型")):
        return "e3", "AI→人喜剧"
    if any(k in t for k in ("写一篇故事", "写个故事", "写一个故事", "写故事", "写小说", "微小说", "续写", "写一篇完整的故事")):
        return "e2", "通用写故事（e2 含 V44 完整短篇）"
    return "base", "未命中规则 → 共享 base 兜底"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", required=True, help="directory containing the 5 adapter dirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--demos", action="store_true", help="use the built-in 6-expert demo requests")
    ap.add_argument("--requests", default="", help="optional JSONL/JSON list of {prompt}")
    ap.add_argument("--compare-base", action="store_true", help="also generate the e0 base answer for every routed request")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        a.base, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).cuda().eval()

    model = None
    for arm in ARMS:
        path = f"{a.adapters}/{ADAPTER_DIRS[arm]}"
        try:
            if model is None:
                model = PeftModel.from_pretrained(base, path, adapter_name=arm)
            else:
                model.load_adapter(path, adapter_name=arm)
            print(f"loaded adapter {arm} <- {path}", flush=True)
        except Exception as ex:
            print(f"WARN adapter {arm} missing: {type(ex).__name__}: {ex}", flush=True)
    if model is None:
        raise SystemExit("no adapters loaded")

    reqs = []
    if a.requests:
        raw = json.load(open(a.requests, encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("requests", [raw])
        reqs = [r["prompt"] if isinstance(r, dict) else str(r) for r in raw]
    else:
        reqs = [p for _, p in DEMOS]

    def gen(prompt: str, arm: str):
        d = DECODE[arm]
        enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      tokenize=True, return_tensors="pt")
        ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).cuda()
        t0 = time.time()
        with torch.no_grad():
            if arm == "base":
                with model.disable_adapter():
                    g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                       max_new_tokens=d["max_new"], do_sample=d["temperature"] > 0,
                                       temperature=d["temperature"], top_p=d["top_p"],
                                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            else:
                model.set_adapter(arm)
                g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   max_new_tokens=d["max_new"], do_sample=d["temperature"] > 0,
                                   temperature=d["temperature"], top_p=d["top_p"],
                                   repetition_penalty=d.get("rep", 1.0),
                                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        return tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True).strip(), round(time.time() - t0, 1)

    out = open(a.out, "w", encoding="utf-8")
    for i, prompt in enumerate(reqs, 1):
        arm, reason = route(prompt)
        ans, secs = gen(prompt, arm)
        rec = {"idx": i, "prompt": prompt, "route": arm, "reason": reason, "answer": ans,
               "chars": len(ans), "secs": secs}
        if a.compare_base and arm != "base":
            b, bsecs = gen(prompt, "base")
            rec["base_answer"] = b
            rec["base_chars"] = len(b)
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{i:2d} -> {arm} ({reason}) {len(ans)} chars {secs}s", flush=True)
    out.close()
    print("DONE", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
