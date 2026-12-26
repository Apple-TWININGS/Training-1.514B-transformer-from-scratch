# -*- coding: utf-8 -*-
"""HF 外部模型 PPL / BPB（同一 held-out 文本，模型各自 tokenizer）。"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH = pathlib.Path("<HOME>/ppl_bench_text.txt")
PROSE = pathlib.Path("<HOME>/repo/ops/eval/_ppl_prose.txt")


@torch.inference_mode()
def score(model, tok, text: str, seq: int, stride: int, max_tokens: int, device) -> dict:
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0][:max_tokens]
    nll_sum, n_tok = 0.0, 0
    for start in range(0, max(1, len(ids) - 1), stride):
        end = min(start + seq, len(ids))
        x = ids[start:end].unsqueeze(0).to(device)
        if x.size(1) < 2:
            continue
        out = model(x).logits
        lp = torch.log_softmax(out[0, :-1].float(), dim=-1)
        tgt = x[0, 1:]
        nll_sum += float(-lp.gather(1, tgt.unsqueeze(1)).squeeze(1).sum())
        n_tok += tgt.numel()
    nll = nll_sum / max(1, n_tok)
    return {"tokens": n_tok, "nll": round(nll, 4), "ppl": round(math.exp(nll), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=60000)
    ap.add_argument("--trust-remote-code", action="store_true")
    a = ap.parse_args()
    name = a.name or a.model.split("/")[-1]
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cuda",
        trust_remote_code=a.trust_remote_code).eval()
    device = next(model.parameters()).device
    bench_text = BENCH.read_text(encoding="utf-8")
    prose_text = PROSE.read_text(encoding="utf-8")
    b = score(model, tok, bench_text, a.seq, a.stride, a.max_tokens, device)
    p = score(model, tok, prose_text, a.seq, a.stride, a.max_tokens, device)
    # BPB（bits per byte）：跨 tokenizer 可比
    bbytes = len(bench_text.encode("utf-8"))
    pbytes = len(prose_text.encode("utf-8"))
    res = {"name": name, "model": a.model,
           "bench_tokens": b["tokens"], "bench_nll": b["nll"], "bench_ppl": b["ppl"],
           "bench_bpb": round(b["nll"] * b["tokens"] / bbytes / math.log(2), 4),
           "prose_tokens": p["tokens"], "prose_nll": p["nll"], "prose_ppl": p["ppl"],
           "prose_bpb": round(p["nll"] * p["tokens"] / pbytes / math.log(2), 4),
           "seconds": round(time.time() - t0, 1)}
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
