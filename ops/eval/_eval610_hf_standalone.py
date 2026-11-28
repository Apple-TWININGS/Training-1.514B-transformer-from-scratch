#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立版 HF/ LoRA 610 评测：只生成答案，输出 jsonl（判分在本地做）。

输出每行 {"suite": "v3"|"tool"|"supp", "qid": int, "q": str, "text": str}
用法：
  python _eval610_hf_standalone.py --base /path/base --adapter /path/adapter --out /root/out610.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH_DIR = pathlib.Path("/root/autodl-tmp/bench")
SUITES = [("v3", 285), ("tool", 125), ("supp", 200)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--bench-dir", default=str(BENCH_DIR))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=256)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    if args.adapter:
        from peft import PeftModel
        print(f"[load] adapter {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    bdir = pathlib.Path(args.bench_dir)
    files = {"v3": bdir / "bench300-v3.json", "tool": bdir / "tool_125.json", "supp": bdir / "supp_200.json"}
    out = open(args.out, "w", encoding="utf-8")
    n = 0
    t0 = time.time()
    for suite, want in SUITES:
        items = json.loads(files[suite].read_text(encoding="utf-8"))
        items = items[:want]
        for it in items:
            q = it.get("q") or it.get("question") or ""
            prompt = f"问：{q}\n答："
            ids = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**ids, max_new_tokens=args.max_new, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            text = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            out.write(json.dumps({"suite": suite, "qid": it.get("qid") or it.get("id") or n,
                                  "q": q, "text": text.strip()}, ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                out.flush()
                print(f"[{suite}] {n} · {time.time()-t0:.0f}s", flush=True)
    out.close()
    print(f"DONE {n} rows -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
