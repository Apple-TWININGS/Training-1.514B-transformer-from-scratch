#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate responses for the OFFICIAL external CMMLU / IFEval sets.

Defaults are the fixed small panels (CMMLU-150, IFEval-150); pass
--cmmlu-file / --ifeval-file for the full official sets (CMMLU 11,582,
IFEval 541).  CMMLU: 0-shot A-D prompt from the project's earlier runner.
IFEval: raw prompt, adaptive length budget, no chat template.

Usage on 002:
  python ops/eval/_external_small_run.py --ckpt ... --name base_sft102 \
      --data-dir docs/bench/external_small --out-dir /root/autodl-tmp/eval/external_small
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import sys
import time

import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("ev610", str(ROOT / "ops/eval/_eval610.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
# external generation is long; use bf16 like the historical IFEval report
import os
ev.EVAL_DTYPE = os.environ.get("EVAL_DTYPE", "bf16")


def adaptive_budget(row: dict, prompt_tokens: int, default: int = 384, cap: int = 1280) -> int:
    b = default
    for iid, kw in zip(row.get("instruction_id_list", []), row.get("kwargs", [])):
        if iid == "length_constraints:number_words" and kw.get("relation") == "at least":
            b = max(b, math.ceil(int(kw["num_words"]) * 1.7) + 64)
        elif iid == "length_constraints:number_sentences" and kw.get("relation") == "at least":
            b = max(b, int(kw["num_sentences"]) * 18 + 64)
        elif iid == "length_constraints:number_paragraphs":
            b = max(b, int(kw["num_paragraphs"]) * 60 + 64)
        elif iid == "combination:repeat_prompt":
            b = max(b, prompt_tokens * 2 + 128)
        elif iid == "keywords:frequency" and kw.get("relation") == "at least":
            b = max(b, 64 + int(kw["frequency"]) * 25)
        elif iid in ("keywords:letter_frequency", "change_case:capital_word_frequency"):
            rel = kw.get("let_relation", kw.get("capital_relation"))
            k = int(kw.get("let_frequency", kw.get("capital_frequency", 0)))
            if rel == "at least":
                b = max(b, 64 + k * 10)
    return min(cap, int(b))


def generate(model, tok: Tokenizer, prompt: str, budget: int):
    ids = tok.encode(prompt).ids
    max_seq = int(getattr(model, "max_seq", 2048))
    budget = min(budget, max_seq - len(ids))
    if budget <= 0:
        return "", 0, "prompt_too_long", len(ids)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    past = None
    out = []
    finish = "length"
    for _ in range(budget):
        logits, past = model(x, past, use_cache=True)
        nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt == ev.EOS:
            finish = "eos"
            break
        out.append(nxt)
        x = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
    return tok.decode(out).strip(), len(out), finish, len(ids)


def run_cmmlu(model, tok, data_dir: pathlib.Path, out_dir: pathlib.Path, name: str,
              cmmlu_file: str = "cmmlu_150.jsonl", resume: bool = False):
    rows = [json.loads(l) for l in (data_dir / cmmlu_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = out_dir / f"{name}_cmmlu.jsonl"
    done = set(); mode = "w"
    if resume and out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(str(json.loads(l).get("id")))
        mode = "a"
    t0 = time.time()
    with out.open(mode, encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            if str(r["id"]) in done:
                continue
            prompt = ("以下是关于{topic}的单项选择题，请直接给出正确答案的选项。\n"
                      "题目：{q}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n答案：").format(
                topic=r["subject"], q=r["q"], a=r["A"], b=r["B"], c=r["C"], d=r["D"])
            resp, n_gen, finish, n_prompt = generate(model, tok, prompt, 8)
            f.write(json.dumps({"id": r["id"], "subject": r["subject"], "prompt": prompt,
                                "response": resp, "answer": r["answer"],
                                "n_new_tokens": n_gen, "finish": finish}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print("cmmlu", i, len(rows), round(time.time() - t0, 1), flush=True)
    print("DONE cmmlu", name, round(time.time() - t0, 1), flush=True)


def run_ifeval(model, tok, data_dir: pathlib.Path, out_dir: pathlib.Path, name: str,
               ifeval_file: str = "ifeval_150.jsonl", resume: bool = False):
    rows = [json.loads(l) for l in (data_dir / ifeval_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = out_dir / f"{name}_ifeval.jsonl"
    done = set(); mode = "w"
    if resume and out.exists():
        for l in out.read_text(encoding="utf-8").splitlines():
            if l.strip():
                done.add(str(json.loads(l).get("key")))
        mode = "a"
    t0 = time.time()
    with out.open(mode, encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            if str(r["key"]) in done:
                continue
            n_prompt = len(tok.encode(r["prompt"]).ids)
            budget = adaptive_budget(r, n_prompt)
            resp, n_gen, finish, n_prompt = generate(model, tok, r["prompt"], budget)
            f.write(json.dumps({"id": str(r["key"]), "key": r["key"], "prompt": r["prompt"],
                                "response": resp, "instruction_id_list": r["instruction_id_list"],
                                "kwargs": r["kwargs"], "max_new_budget": budget,
                                "n_new_tokens": n_gen, "finish": finish}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0:
                print("ifeval", i, len(rows), round(time.time() - t0, 1), flush=True)
    print("DONE ifeval", name, round(time.time() - t0, 1), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data-dir", default="docs/bench/external_small")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--which", choices=["both", "cmmlu", "ifeval"], default="both")
    ap.add_argument("--cmmlu-file", default="cmmlu_150.jsonl")
    ap.add_argument("--ifeval-file", default="ifeval_150.jsonl")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    data_dir = (ROOT / a.data_dir).resolve()
    out_dir = pathlib.Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    model = ev.build(a.ckpt)
    if a.which in ("both", "cmmlu"):
        run_cmmlu(model, tok, data_dir, out_dir, a.name, a.cmmlu_file, a.resume)
    if a.which in ("both", "ifeval"):
        run_ifeval(model, tok, data_dir, out_dir, a.name, a.ifeval_file, a.resume)
    del model; torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
