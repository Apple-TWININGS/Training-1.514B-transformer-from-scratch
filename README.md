# Laniakea-1.5B — a 1.5B Transformer trained from scratch

A 1.51B-parameter modern decoder (d=2304, 28 layers, 16 heads, 4 KV heads, SwiGLU 5120,
RoPE, QK-norm, tied embeddings, 4096-token context) trained from scratch on two A800s,
and used as the model layer of an OSS risk/compliance audit chat product:
**295** for front-end chat, **305** for safety. English is the primary README;
中文版见 [`README.zh.md`](README.zh.md). Full run history lives in the archive notes below.

## Status — 2026-12-05

| | |
|---|---|
| **v8i3 continuation (running)** | from step 172,150 / 33.89B tokens for **+12.5B tokens → 45.825B**; `step 172,390`, **21.0k tok/s**, 4 processes, final restart 17:13 on 002 (2×A800, DDP + `torch.compile`) |
| **v8i3 mix (12.5B)** | new_zh **5.800B**, MNBVC **1.300B**, `new_subject` 0.150B, `new_project_code` 0.035B, `new_k12` 0.015B, `new_letter` 0.0006B, `new_user_dialogue` 0.0002B, replay 2.157B (17.3%), code 1.582B, English 1.48B, math 0.89B, encyclopedia 0.600B |
| **Data audit** | full-document hash check new_zh ↔ MNBVC: **38 shared docs / 14,337 tokens** (0.002% of MNBVC docs); OCR index pages removed from `new_subject`; K12 merged from 魔搭 `OpenDataLab/K12textbook`; old `new_dialogue` and `extra_knowledge` buckets removed |
| **Observed step loss** | v8i3 first 21 logged steps: all-bucket mean **2.465**, new_zh mean **2.37** (max 2.97); this is batch-level loss, not per-bucket validation |
| **Reference held-out validation (v7 checkpoint)** | **3.4463** vs resume93 **3.9502** at step 173,250 (0.74B new tokens): **−0.504 nat** (seq 4096, document-aligned Chinese held-out set) |
| **32B LoRA (side track)** | Qwen3-32B + OSS LoRA, 4-bit NF4 DDP on 2×A800: 28.6 s/step × 1,472 ≈ **11.6 h**; evaluation pending |
| **Main run** | 36B-token budget, 183,105 steps of 196,608 tokens; final base `base100p` done; the 93% snapshot is the v7/v8 starting point |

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

### SFT length audit (2026-12-05)

The 295 and 305 arms are under-answering, not just "concise": on the frozen 610 set, 295 has a
median answer of **62 characters**, **48.5%** of answers are at most one sentence, and the
knowledge dimension has a median of **25 characters** with **51.7%** one-sentence answers.
305 is nearly identical (median 64, 45.1% one-sentence; knowledge median 25, 49.4%).
Some one-sentence knowledge answers are also factually wrong (water density 9.2 g/cm³,
1011₂ = 36). The audit and examples are in
[`docs/bench/295-305-length-audit-20261205.md`](docs/bench/295-305-length-audit-20261205.md).
The fix belongs in SFT data, not in the CPT mixture: short social replies stay short, while
knowledge/technical questions need multi-paragraph answers and a length-matching rubric.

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
  post-training arms, measurement-error cautions, v7/v8 continuation.
- Corpus ledgers: [`docs/data/v8i3-corpus-ledger-20261205.md`](docs/data/v8i3-corpus-ledger-20261205.md),
  [`docs/data/v8h-corpus-ledger-20261205.md`](docs/data/v8h-corpus-ledger-20261205.md),
  [`docs/data/v8g-bucket-ledger-20261205.md`](docs/data/v8g-bucket-ledger-20261205.md)
- SFT length audit: [`docs/bench/295-305-length-audit-20261205.md`](docs/bench/295-305-length-audit-20261205.md);
  v8i bucket spotcheck: [`docs/data/v8i-spotcheck-20261205.md`](docs/data/v8i-spotcheck-20261205.md)
- Launch/preflight gates: [`docs/status/v7-launch-20261204.md`](docs/status/v7-launch-20261204.md),
  [`docs/status/v7-preflight-20261204.md`](docs/status/v7-preflight-20261204.md)
- Boards: [`docs/bench/board610.json`](docs/bench/board610.json),
  [`docs/bench/hardbench-v1-leaderboard-20261202.md`](docs/bench/hardbench-v1-leaderboard-20261202.md)
- Historical README (before the 2026-12-04 trim): [`docs/_archive-README-20261204.md`](docs/_archive-README-20261204.md)

## Licence

See [`LICENSE`](LICENSE). Model weights and data artefacts are produced by this repository;
third-party evaluation models retain their own licences.
