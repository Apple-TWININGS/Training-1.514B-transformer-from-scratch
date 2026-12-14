# -*- coding: utf-8 -*-
"""610 公平评测：Qwen 系模型 + 可选 LoRA，可切换 raw("问/答") 或 chat_template 协议。

用法：
  python eval610_fair.py --base /root/autodl-tmp/qwen25-7b --adapter /root/autodl-tmp/lora_qwen7b_domain \
      --mode chat --max-new 256 --out /root/autodl-tmp/eval_hf/qwen7b_lora_chat.jsonl
或  --mode raw
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH_DIR = pathlib.Path("/root/autodl-tmp/bench")
SUITES = [("v3", "bench300-v3.json"), ("tool", "tool_125.json"), ("supp", "supp_200.json")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--mode", choices=["raw", "chat"], default="chat")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--bench-dir", default=str(BENCH_DIR))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    if a.adapter:
        from peft import PeftModel
        print(f"[load] adapter {a.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    outs = []
    t0 = time.time()
    for suite, fname in SUITES:
        f = pathlib.Path(a.bench_dir) / fname
        items = json.loads(f.read_text(encoding="utf-8"))
        for it in items:
            q = it.get("q") or ""
            if a.mode == "chat":
                msgs = [{"role": "user", "content": q}]
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            else:
                prompt = f"问：{q}\n答："
            ids = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**ids, max_new_tokens=a.max_new, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            text = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            outs.append({"suite": suite, "qid": int(it.get("id", len(outs) + 1)), "q": q, "text": text})
            if len(outs) % 50 == 0:
                print(f"[{a.mode}] {len(outs)} · {time.time()-t0:.0f}s", flush=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r in outs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("DONE", len(outs), a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
