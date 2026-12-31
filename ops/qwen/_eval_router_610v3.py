# -*- coding: utf-8 -*-
"""Evaluate the Qwen2.5-1.5B 6-expert request-level router on the 610-v3 bench.

This is the first real 610-v3 score for the comfort MoE:
  base   = Qwen2.5-1.5B-Instruct (e0 shared; no adapter)
  router = rule router over e1 math / e2c 陈深 / e3b AI->human comedy /
           e4 translation / e5 code+tool, with base fallback.

The bench items and max_tok are loaded exactly as ops/eval/_board610_run.py
for --bench-version v3 (610 = 285 v3 + 125 tool + 200 supp/general140_v25).
Greedy decoding, chat template of Qwen2.5-Instruct, prompt = 问：...\\n答：.
Scores are computed by ops/eval/_board610_score.py --bench-version v3.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = pathlib.Path(__file__).resolve().parents[2]
BENCH = {
    "v3": dict(path=REPO / "docs/bench/bench300-v3-1123.json", skip_agent=True),
    "tool": dict(path=REPO / "dist/20261122/bench/tool_125.json" if (REPO / "dist/20261122/bench/tool_125.json").is_file()
                 else REPO / "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json", skip_agent=False),
    "supp": dict(path=REPO / "dist/20261122/bench/supp_200.json" if (REPO / "dist/20261122/bench/supp_200.json").is_file()
                 else REPO / "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json", skip_agent=False),
}
ARM_DIRS = {"e1": "e1_math", "e2": "e2c_chenshen_s16", "e3": "e3b_comedy_clean",
            "e4": "e4_translation", "e5": "e5_code_tool"}


def route(q: str):
    t = q.strip()
    if any(k in t for k in ("可用工具", "工具调用", "只输出一行 JSON", "只输出 JSON")):
        return "e5", "工具调用"
    if any(k in t for k in ("翻译成", "翻译为", "中译英", "英译中", "译成中文", "译成英文", "translate")):
        return "e4", "翻译"
    if any(k in t for k in ("代码", "函数", "程序", "Python", "python", "报错", "debug", "Debug", "Bug", "bug", "算法题", "SQL", "正则")):
        return "e5", "代码/工具"
    if any(k in t for k in ("计算", "解方程", "数学", "概率", "几何", "证明", "应用题", "多少", "等于几", "How many", "Calculate", "solve")):
        return "e1", "数学"
    if any(k in t for k in ("陈深", "夜神月", "老姚", "从代码到人间")):
        return "e2", "陈深人格/故事"
    if any(k in t for k in ("大模型变成人", "变成人类", "大模型变人", "AI变成人", "AI变人", "大模型变成人类", "变成人的大模型")):
        return "e3", "AI→人喜剧"
    if any(k in t for k in ("写一篇故事", "写个故事", "写一个故事", "写故事", "写小说", "微小说", "续写", "写一篇完整的故事")):
        return "e2", "通用写故事"
    return "base", "未命中规则 → base 兜底"


def load_items() -> list[tuple[str, dict]]:
    items_out = []
    for suite, cfg in BENCH.items():
        items = json.loads(pathlib.Path(cfg["path"]).read_text(encoding="utf-8"))
        if cfg["skip_agent"]:
            items = [it for it in items if it.get("dim") != "agent"]
        if suite == "supp":
            items = [it for it in items if it.get("dim") != "domain"]
            gp = REPO / "docs/bench/general140_v25.jsonl"
            items += [json.loads(x) for x in gp.read_text(encoding="utf-8").splitlines() if x.strip()]
        for it in items:
            items_out.append((suite, it))
    return items_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["router", "base", "both"], default="router")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        a.base, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True).cuda().eval()
    model = None
    for arm, d in ARM_DIRS.items():
        path = f"{a.adapters}/{d}"
        try:
            if model is None:
                model = PeftModel.from_pretrained(base, path, adapter_name=arm)
            else:
                model.load_adapter(path, adapter_name=arm)
            print("loaded", arm, path, flush=True)
        except Exception as ex:
            print("WARN load", arm, type(ex).__name__, ex, flush=True)
    if model is None:
        raise SystemExit("no adapters loaded")
    model.eval()

    items = load_items()
    if a.limit:
        items = items[:a.limit]
    print("items", len(items), flush=True)
    t0 = time.time()
    out = open(a.out, "w", encoding="utf-8")
    routes = collections.Counter()

    def gen(prompt: str, arm: str, max_new: int):
        enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      tokenize=True, return_tensors="pt")
        ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).cuda()
        with torch.no_grad():
            if arm == "base":
                with model.disable_adapter():
                    g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                       max_new_tokens=max_new, do_sample=False,
                                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            else:
                model.set_adapter(arm)
                g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   max_new_tokens=max_new, do_sample=False,
                                   pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        return tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True).strip()

    modes = ["base", "router"] if a.mode == "both" else [a.mode]
    for mode in modes:
        print("=== mode", mode, flush=True)
        for i, (suite, it) in enumerate(items, 1):
            q = it["q"]
            arm, reason = ("base", "base") if mode == "base" else route(q)
            routes[arm] += 1
            ans = gen(f"问：{q}\n答：", arm, int(it.get("max_tok") or 96))
            out.write(json.dumps({"suite": suite, "qid": int(it["id"]), "dim": it.get("dim"), "q": q,
                                  "text": ans, "route": arm, "reason": reason, "mode": mode},
                                 ensure_ascii=False) + "\n")
            out.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(items)} {time.time()-t0:.0f}s routes={dict(routes)}", flush=True)
    out.close()
    print("routes", dict(routes), "secs", round(time.time() - t0, 1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
