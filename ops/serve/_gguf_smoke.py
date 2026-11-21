# -*- coding: utf-8 -*-
"""用 llama.cpp 加载导出的 GGUF，跑一句话验证（2026-11-21）"""
import sys
import time

from llama_cpp import Llama

path = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/Laniakea-1.5B-q8-test.gguf"
t0 = time.time()
llm = Llama(model_path=path, n_ctx=1024, n_threads=8, verbose=False)
print(f"加载 {time.time()-t0:.1f}s")

for prompt in ("问：OSS 是什么公司？\n答：", "Q: What is the capital of Australia?\nA:"):
    t1 = time.time()
    out = llm(prompt, max_tokens=48, temperature=0.7, stop=["\n\n"], echo=False)
    txt = out["choices"][0]["text"]
    dt = time.time() - t1
    print(f"\n[{dt:.1f}s] {prompt!r}\n  → {txt[:160]!r}")
