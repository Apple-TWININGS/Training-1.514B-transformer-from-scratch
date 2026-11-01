# -*- coding: utf-8 -*-
"""用 HF 模型（Qwen 0.8B / 混元 0.5B）跑任意一份 bench json（这里用于分级工具题）。

为什么单独写：`ops/_bench_hf.py` 是绑定在固定卷子上的；分级题要能指定 `--bench`。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

R = pathlib.Path("/root/autodl-tmp/rf")
sys.path.insert(0, str(R))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF 目录")
    ap.add_argument("--name", default="")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = a.name or pathlib.Path(a.model).name
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16 if a.device == "cuda" else torch.float32,
        device_map=a.device, trust_remote_code=True)
    model.eval()

    items = json.loads(pathlib.Path(a.bench).read_text(encoding="utf-8"))
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            prompt = it["q"]
            if getattr(tok, "chat_template", None):
                text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                               tokenize=False, add_generation_prompt=True)
            else:
                text = f"问：{prompt}\n答："
            ids = tok(text, return_tensors="pt", add_special_tokens=False).to(a.device)
            cap = int(it.get("max_tok") or 200)
            with torch.no_grad():
                gen = model.generate(**ids, max_new_tokens=cap, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            text_out = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            f.write(json.dumps({"qid": it["id"], "model": name, "text": text_out,
                                "stop_why": "eos", "max_tok": cap}, ensure_ascii=False) + "\n")
            if i % 5 == 0:
                print(f"  {i}/{len(items)} · {time.time()-t0:.0f}s", flush=True)
    print(f"→ {out} · {len(items)} 题 · {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
