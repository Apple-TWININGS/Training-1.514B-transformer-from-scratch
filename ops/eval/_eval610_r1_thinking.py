# -*- coding: utf-8 -*-
"""推理模型（R1-Distill 系列）专用 610 评测：chat template + 思考预算 + 抽取最终答案。

背景：R1 蒸馏模型在「问：…\\n答：」+256 token 的旧协议下会把预算全花在思考上，
代码题为 0/1 分是协议伪影（见 docs/bench/DeepSeek重判-20261126.md 的旁注）。

协议：
  · chat template（tokenizer 自带），add_generation_prompt=True；
  · max_new_tokens 默认 4096（思考预算），greedy；
  · 抽取：取最后一个 <｜end▁of▁thinking｜> 之后的内容作为最终答案；没有则用全文；
  · 判分：把「最终答案」交回 judge_v5（code 维走执行判据）。

用法（051）：
  python ops/eval/_eval610_r1_thinking.py --model /root/autodl-tmp/models/r1-1p5b \
      --name r1-1.5b-think --dims code,reasoning --out /root/autodl-tmp/eval/r1_1p5b_think.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path("/root/repo")
BENCH = [("v3", ROOT / "docs/bench/bench300-v3-1123.json"),
         ("tool", ROOT / "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json"),
         ("supp", ROOT / "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json")]


MARKERS = ["<｜end▁of▁thinking｜>", " response", "<｜end▁of▁thinking｜>", "</think>"]


def extract_final(text: str) -> str:
    best = -1
    for m in MARKERS:
        i = text.rfind(m)
        if i > best:
            best = i + len(m)
    return text[best:].strip() if best >= 0 else text.strip()


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dims", default="code")
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    want = set(x.strip() for x in a.dims.split(",") if x.strip())
    items = []
    for suite, p in BENCH:
        if not p.is_file():
            continue
        for it in json.loads(p.read_text(encoding="utf-8")):
            if suite == "v3" and it.get("dim") == "agent":
                continue
            if it.get("dim") in want:
                items.append((suite, it))
    if a.limit:
        items = items[: a.limit]
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                 device_map="cuda", trust_remote_code=True).eval()
    print(f"{a.name}: {len(items)} 题 | dims={sorted(want)} | max_new={a.max_new}", flush=True)
    out, t0 = [], time.time()
    for i in range(0, len(items), a.batch):
        chunk = items[i:i + a.batch]
        prompts = []
        for _suite, it in chunk:
            try:
                p = tok.apply_chat_template([{"role": "user", "content": it["q"]}],
                                            tokenize=False, add_generation_prompt=True)
            except Exception:
                p = f"问：{it['q']}\n答："
            prompts.append(p)
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=2048).to("cuda")
        gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        for (suite, it), seq, in_ids in zip(chunk, gen, enc["input_ids"]):
            raw = tok.decode(seq[in_ids.shape[-1]:], skip_special_tokens=True)
            out.append({"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"),
                        "raw": raw[:20000],
                        "text": extract_final(raw)})
        took = time.time() - t0
        print(f"  {min(i + a.batch, len(items))}/{len(items)}  {took:.0f}s "
              f"({took / min(i + a.batch, len(items)):.1f}s/题)", flush=True)
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"写出 {p} · {len(out)} 条 · {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
