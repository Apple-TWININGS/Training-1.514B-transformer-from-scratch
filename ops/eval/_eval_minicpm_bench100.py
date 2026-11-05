"""用 MiniCPM-1B 跑我们的 bench_100_v1，产出与自家臂同格式的答案文件。

对照组选择
----------
MiniCPM-1B-sft：1,473,048,576 参数（d=1536/L=52/h24/kv8/hidden3840/vocab73440）
我们       ：1,513,627,776 参数（d=2304/L=28/h16/kv4/hidden5120/vocab65536）
参数量差 2.7% —— 最公平的对照。

输出格式与 `b100_<arm>.jsonl` 一致（{id, cat, answer}），
可直接喂给 `ops/eval/_judge_bench100.py` 用 DeepSeek 裁判打分。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH = "/root/repo/docs/bench/bench_100_v1.json"
OUT = "/root/autodl-tmp/b100_minicpm1b.jsonl"


def is_degenerate(t: str) -> bool:
    if len(t) < 4:
        return True
    for n in (4, 6, 8):
        if len(t) >= n * 5:
            g = [t[i:i + n] for i in range(0, min(len(t) - n + 1, 400), n)]
            if g and len(set(g)) / len(g) < 0.35:
                return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/minicpm")
    ap.add_argument("--bench", default=BENCH)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    print(f"加载 {a.model}")
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
        device_map="cuda:0", low_cpu_mem_usage=True)
    model.eval()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  参数量 {n_par:,}")

    bench = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    items = []
    for cat in ("logic", "regs", "contract", "calc"):
        for it in bench.get(cat) or []:
            items.append((it["id"], cat, it.get("q", "")))
    if a.limit:
        items = items[:a.limit]
    print(f"共 {len(items)} 题\n")

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as fh, torch.inference_mode():
        for qid, cat, q in items:
            msgs = [{"role": "user", "content": q}]
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                text = q
            ids = tok(text, return_tensors="pt").to(model.device)
            g = model.generate(
                **ids, max_new_tokens=a.max_new, do_sample=False,
                repetition_penalty=1.15, no_repeat_ngram_size=3,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
            ans = tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            if is_degenerate(ans):
                ans = ""
            fh.write(json.dumps({"id": qid, "cat": cat, "answer": ans},
                                ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
            if n % 10 == 0:
                print(f"  {n}/{len(items)} · 最后一题答案长度 {len(ans)}", flush=True)

    print(f"\n完成 {n} 题 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
