"""Greedy generation for external IFEval / BBH on 051 using _eval610.build()."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/root/repo")

import torch
from tokenizers import Tokenizer


def load_eval_module():
    spec = importlib.util.spec_from_file_location("ev610", "/root/repo/ops/eval/_eval610.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    return ev


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", choices=["ifeval", "bbh"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--max-new", type=int, required=True)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--progress-every", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ev = load_eval_module()
    ev.EVAL_DTYPE = "" if args.dtype == "fp32" else args.dtype
    ev.DEVICE = "cuda"
    tok = Tokenizer.from_file(ev.TOK)
    eos = ev.EOS
    print(f"[load] {args.benchmark} ckpt={args.ckpt} dtype={ev.EVAL_DTYPE or 'fp32'} ...", flush=True)
    t_load = time.time()
    model = ev.build(args.ckpt)
    load_s = time.time() - t_load
    print(f"[ready] load={load_s:.1f}s max_seq={getattr(model, 'max_seq', None)} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    total = len(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                if rec.get("response") is not None and rec.get("finish_reason"):
                    done.add(rec["id"])
            except Exception:
                pass
        print(f"[resume] {len(done)} records already complete in {out_path}", flush=True)
    mode = "a" if out_path.exists() else "w"

    @torch.inference_mode()
    def generate(prompt: str, max_new: int):
        ids = tok.encode(prompt).ids
        if not ids:
            raise ValueError("empty prompt")
        max_seq = int(getattr(model, "max_seq", 2048))
        budget = min(max_new, max_seq - len(ids))
        if budget <= 0:
            return "", 0, "prompt_too_long", len(ids), 0.0
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        past = None
        generated: list[int] = []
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
    all_tokens = 0
    new_records = 0
    with out_path.open(mode, encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            rid = str(row["id"])
            if rid in done:
                continue
            if args.benchmark == "ifeval":
                prompt = row["prompt"]
            else:
                prompt = row["input"].rstrip() + args.suffix
            response, n_gen, finish, n_prompt, elapsed = generate(prompt, args.max_new)
            rec = {
                "id": rid,
                "task": row.get("task"),
                "index": row.get("index"),
                "prompt": row["prompt"] if args.benchmark == "ifeval" else row["input"],
                "model_prompt": prompt,
                "response": response,
                "target": row.get("target"),
                "n_prompt_tokens": n_prompt,
                "n_new_tokens": n_gen,
                "finish_reason": finish,
                "elapsed_s": round(elapsed, 3),
                "tok_s": round(n_gen / elapsed, 2) if elapsed > 0 else 0.0,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            all_tokens += n_gen
            new_records += 1
            if i % args.progress_every == 0 or i == total:
                wall = time.time() - t_all
                print(f"[{args.benchmark}] {i}/{total} new={new_records} tok={all_tokens} "
                      f"wall={wall:.1f}s avg={all_tokens/max(wall,1e-6):.2f} tok/s "
                      f"last={n_gen}tok/{elapsed:.2f}s finish={finish}", flush=True)
            if i % 50 == 0:
                gc.collect()
                torch.cuda.empty_cache()

    summary = {
        "benchmark": args.benchmark,
        "ckpt": args.ckpt,
        "input": args.input,
        "output": str(out_path),
        "dtype": args.dtype,
        "max_new": args.max_new,
        "suffix": args.suffix,
        "n_input": total,
        "n_done_total": len(done) + new_records,
        "n_new_this_run": new_records,
        "n_new_tokens_this_run": all_tokens,
        "wall_s_this_run": round(time.time() - t_all, 2),
        "load_s": round(load_s, 2),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    Path(args.summary).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE] " + json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
