# Laniakea-1.5B — a 1.5B Transformer trained from scratch

A 1.51B-parameter modern decoder (d=2304, 28 layers, 16 heads, 4 KV heads, SwiGLU 5120,
RoPE, QK-norm, tied embeddings, 4096-token context) trained from scratch on two A800s,
and used as the model layer of an OSS risk/compliance audit chat product:
**295** for front-end chat, **305** for safety. English is the primary README;
中文版见 [`README.zh.md`](README.zh.md). Full run history lives in the archive notes below.

## Status — 2026-12-04

| | |
|---|---|
| **v7 continuation (running)** | from the 93% snapshot `resume93` (step 169,500 / 33.33B tokens) for **+12.5B tokens → 45.825B**; step ~169.5k at restart, **21.7k tok/s**, ETA ~2026-12-11 on 002 (2×A800, DDP + `torch.compile`) |
| **v7 held-out validation** | **3.4463** vs resume93 **3.9502** at step 173,250 (0.74B new tokens): **−0.504 nat** on a document-aligned Chinese held-out set (seq 4096) |
| **v7 mix (12.5B)** | new_zh **7.08B (56.6%)**, replay **2.5B (20%)**, new foreign en/code/math 1.6B, encyclopedia 0.40B, extras 0.50B, instr 0.20B, behaviour 0.05B, format maintenance 0.22B |
| **32B LoRA (side track)** | Qwen3-32B + OSS LoRA, 4-bit NF4 DDP on 2×A800 with packed blocks: 28.6 s/step × 1472 ≈ **11.6 h**; evaluation pending (~16:50) |
| **Main run** | 36B-token budget, 183,105 steps of 196,608 tokens; final base `base100p` done; the 93% snapshot is the v7 starting point |

## Results (same semantic ruler; 295 = 289 / 246)

| model | 610 sem | 500 sem | note |
|---|---:|---:|---|
| OSS-1.5B legal-boost (304) | **293** | 250 | best 610 on this ruler |
| safety-boost (305) | 291 | 249 | product safety arm |
| repro295mix | 290 | 246 | **product front recipe** |
| 295 chatfix | 289 | 246 | front-end baseline |
| V10-fmt | 288 | **249** | best 500; format specialisation |
| Qwen2.5-7B + OSS LoRA (ours) | **549** | 442 | 7B with our LoRA recipe |
| Qwen3-32B (reference) | 566 | 458 | API semantic rejudge |

**HardBench v1 (90 deterministic items):** Qwen3-32B **62/90** (current #1); our best 1.5B arms **32/90**; direct table answering stays 0–5/20 for 1.5B — tables must go through tool execution.

> Judge note (2026-12-04): the arith/table rule "take the last number" marks every one of
> **117 tool-calling answers wrong**; executing the emitted `calc` expressions shows **28 were
> correct**, moving `exprv0` from 11/50 to 21/50. Reports now split **strict** (one number only)
> and **executed** (tool run) columns, and archive full answers — the old 300-char truncation
> made 32 rows unreproducible. See §7 of [`docs/status/v7-launch-20261204.md`](docs/status/v7-launch-20261204.md).

## Repository map

```
ops/train/        trainer (DDP + compile), sampler, validation, monitor
ops/corpus/       corpus builders, audits, dedup, tokenizer bins
ops/sft/          SFT / LoRA / QLoRA (1.5B and 32B)
ops/eval/         610 ruler, HardBench, semantic rejudge
ops/serve/        OpenAI-compatible adapter, vLLM serving, RAG
research/         model, trainer, schedules
paper/paper.tex   the paper (LaTeX)
docs/status/      run logs, gates, launch/verification notes
docs/bench/       boards, HardBench, judge versions
config-1_5b.yaml  model config
```

## Quick start

```bash
# unit tests / smoke
python -m pytest -q

# reproduce the v7 continuation (see the launch note for full flags and paths)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2_smoke.py \
  --config config-1_5b.yaml --micro 3 --seq 4096 --accum 8 \
  --out /path/to/ckpt --tokens 45.825e9 --stages 0.75,0.90 --lr 1e-4
```

Runs are auditable: corpus ledger, checkpoints, per-row evaluation sheets and judge versions
are all in `docs/`. A 2-hour monitor writes loss/tok/s/gnorm/val to `docs/bench/v7-monitor.jsonl`;
the anneal checkpoint at step ≥209,700 is snapshotted to `resume90p_v7_anneal.pt`.

## Documentation

- Paper: [`paper/paper.tex`](paper/paper.tex) — from-scratch 1.5B run, WSD schedule, data audit,
  post-training arms, measurement-error cautions, v7 continuation.
- Launch/preflight gates: [`docs/status/v7-launch-20261204.md`](docs/status/v7-launch-20261204.md),
  [`docs/status/v7-preflight-20261204.md`](docs/status/v7-preflight-20261204.md)
- Boards: [`docs/bench/board610.json`](docs/bench/board610.json),
  [`docs/bench/hardbench-v1-leaderboard-20261202.md`](docs/bench/hardbench-v1-leaderboard-20261202.md)
- Historical README (before the 2026-12-04 trim): [`docs/_archive-README-20261204.md`](docs/_archive-README-20261204.md)

## Licence

See [`LICENSE`](LICENSE). Model weights and data artefacts are produced by this repository;
third-party evaluation models retain their own licences.
