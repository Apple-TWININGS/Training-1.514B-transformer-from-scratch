"""Sharded adaptive-budget greedy generation for IFEval on 051.

Same _eval610.build() loader/tokenizer, greedy decode, EOS stop. Each prompt's
max_new is derived deterministically from its explicitly stated length
requirements; this is a generation compute budget, not a change to scoring.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/repo")
import torch
from tokenizers import Tokenizer


def adaptive_budget(row, prompt_tokens: int, default: int = 384, cap: int = 1280) -> int:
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--default-max-new", type=int, default=384)
    ap.add_argument("--cap-max-new", type=int, default=1280)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--progress-every", type=int, default=10)
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    spec = importlib.util.spec_from_file_location("ev610", "/root/repo/ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.EVAL_DTYPE = "" if args.dtype == "fp32" else args.dtype
    ev.DEVICE = "cuda"
    tok = Tokenizer.from_file(ev.TOK)
    eos = ev.EOS
    print(f"[load] ifeval adaptive ckpt={args.ckpt} dtype={ev.EVAL_DTYPE or 'fp32'} "
          f"shard={args.shard_index}/{args.shard_count} default={args.default_max_new} cap={args.cap_max_new}", flush=True)
    t0 = time.time()
    model = ev.build(args.ckpt)
    load_s = time.time() - t0
    print(f"[ready] load={load_s:.1f}s max_seq={getattr(model, 'max_seq', None)} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    rows = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for i, r in enumerate(rows) if i % args.shard_count == args.shard_index]
    total = len(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                if rec.get("response") is not None and rec.get("finish_reason"):
                    done.add(str(rec["id"]))
            except Exception:
                pass
    mode = "a" if out_path.exists() else "w"
    print(f"[work] shard rows={total} done={len(done)} pending={total-len(done)}", flush=True)

    @torch.inference_mode()
    def generate(prompt: str, budget: int):
        ids = tok.encode(prompt).ids
        max_seq = int(getattr(model, "max_seq", 2048))
        budget = min(budget, max_seq - len(ids))
        if budget <= 0:
            return "", 0, "prompt_too_long", len(ids), 0.0
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        past = None
        generated = []
        finish = "length"
        t0 = time.perf_counter()
        for _ in range(budget):
            logits, past = model(x, past, use_cache=True)
            nxt = int(torch.argmax(logits[0, -1]).item())
            if nxt == eos:
                finish = "eos"
                break
            generated.append(nxt)
            x = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
        elapsed = time.perf_counter() - t0
        del past, x
        return tok.decode(generated).strip(), len(generated), finish, len(ids), elapsed

    t_all = time.time()
    n_new = 0
    tokens_new = 0
    with out_path.open(mode, encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            rid = str(row["key"])
            if rid in done:
                continue
            n_prompt = len(tok.encode(row["prompt"]).ids)
            budget = adaptive_budget(row, n_prompt, args.default_max_new, args.cap_max_new)
            resp, n_gen, finish, n_prompt, elapsed = generate(row["prompt"], budget)
            rec = {
                "id": rid,
                "key": row["key"],
                "prompt": row["prompt"],
                "response": resp,
                "instruction_id_list": row["instruction_id_list"],
                "kwargs": row["kwargs"],
                "max_new_budget": budget,
                "n_prompt_tokens": n_prompt,
                "n_new_tokens": n_gen,
                "finish_reason": finish,
                "elapsed_s": round(elapsed, 3),
                "tok_s": round(n_gen / elapsed, 2) if elapsed > 0 else 0.0,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_new += 1
            tokens_new += n_gen
            if n_new % args.progress_every == 0 or i == total:
                wall = time.time() - t_all
                print(f"[ifeval s{args.shard_index}] i={i}/{total} new={n_new} tok={tokens_new} "
                      f"wall={wall:.1f}s avg={tokens_new/max(wall,1e-6):.2f} tok/s "
                      f"last={n_gen}/{budget} {finish} {elapsed:.2f}s", flush=True)
            if n_new % 40 == 0:
                gc.collect()
                torch.cuda.empty_cache()

    summary = {
        "benchmark": "ifeval",
        "protocol": "sharded adaptive max_new budget",
        "ckpt": args.ckpt,
        "input": args.input,
        "output": str(out_path),
        "dtype": args.dtype,
        "default_max_new": args.default_max_new,
        "cap_max_new": args.cap_max_new,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "n_shard_rows": total,
        "n_done_total": len(done) + n_new,
        "n_new_this_run": n_new,
        "n_new_tokens_this_run": tokens_new,
        "wall_s_this_run": round(time.time() - t_all, 2),
        "load_s": round(load_s, 2),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE] " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
