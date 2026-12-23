# Laniakea-1.5B — a 1.5B Transformer trained from scratch

A 1.51B-parameter modern decoder (d=2304, 28 layers, 16 heads, 4 KV heads, SwiGLU 5120,
RoPE, QK-norm, tied embeddings, 4096-token context), trained from scratch on 2×A800.
中文版见 [`README.zh.md`](README.zh.md)。

## Current status — 2026-12-23

| | |
|---|---|
| **Base / CPT** | raw 233k base `ckpt_a3/latest.pt`; **V19 2.5B knowledge CPT completed** on 002 (final step **245,716**, 48.31B tokens seen, 2×A800). Base CMMLU full **24.97%**. |
| **Best CMMLU** | **V19 SFT-2 = 3,229 / 11,582 (27.88%)**; V16 = 3,197 (27.60%), V15 2,934 (25.33%), V14 2,916 (25.18%). Base → SFT-2 +2.91pp; target 40% not reached. |
| **SFT-3** | CMMLU continuation from V19 SFT-2: 2,400 steps, lr 2e-7; completed but CMMLU-335 fell to **87/335 (25.97%)** from SFT-2's 94/335 (28.06%), so it did not improve on the smoke test. |
| **Best clean SFT** | **V5 clean**: 610 clean **rule 330 / semantic 361**; small-model pilot **24/50**; GSM8K-100 **15%**; newbench 21/80. |
| **Code / tool arm** | **V11 HardBench**: HardBench v1 **37/90**; tool arith **22/30**, table **10/10**; code correct 8/30, execution 30/30; 610 317/348. |
| **Story arm** | **V7d**: story judge **1.20/5** (best story arm). |
| **CMMLU full test** | **V16 = 3,197 / 11,582 (27.60%)** — V14 2,916 (25.18%), V15 2,934 (25.33%). Target 40% is in progress. |
| **Small-model pilot 50** | V5 clean 24/50; V11 27/50; V7d 23/50. CMMLU-335: 91/90/90; GSM8K-100: 15% / 12% / 19%. |
| **V19 CPT data** | new **1.664B** (reasoning 699M, English 468M, encyclopedia 497M) + old clean **0.836B** (wiki 695M, code 80M, math 30M, en 20M, multicode 11M) = **2.5B**; every profile <1 pass. |
| **Release** | No HF release yet. V5 clean is the clean short-answer/compliance candidate. |

> 2026-12-23 updates: V19 2.5B knowledge CPT completed; two-stage SFT recovery reached **27.88%** on the full
> official CMMLU test (base 24.97%, V16 27.60%).  The 40% target is still open; SFT-3 is running.
> Full per-run ledgers: [`SFT账本-20261216.md`](docs/sft/SFT账本-20261216.md),
> [`V19 SFT result`](docs/sft/sft-v19-cmmlu-20261223.md).

## What the model is good at today
- **Clean short Chinese answers / compliance** — V5 clean (610 clean 330 rule / 361 semantic).
- **Code and tool calling** — V11 HardBench (37/90; tool arithmetic/table, executable code).
- **Story / creative** — V7d (story judge 1.20/5).
- **CMMLU** — V19 SFT-2 **27.88%** on the official full test (V16 27.60%); the 40% target remains open.
- **Instruction following / JSON / product tasks** — pilot 50 product dimension 6–8/10 across arms.

## Selected technical findings (conference notes)

These are the highest-signal findings from the 2026-12 run; the full historical run log is in the archive.

1. **The evaluation ruler is part of the result.** For the same V14 checkpoint, a 335-question CMMLU subset gave 29.0%, while the official 11,582-question zero-shot test gave **25.18%** — a 3.8-point gap. We now treat the full official protocol as the reference and use subsets only as smoke tests.
2. **Prompt-format alignment helps CMMLU; knowledge CPT alone did not deliver 40%.** V14 → V15 (10k generated MCQ SFT): 25.18% → 25.33% (+0.15pp). V15 → V16 (same MCQ re-formatted to the official zero-shot template, 1,200 steps): **25.33% → 27.60% (+2.27pp, +263 questions)**. V19 2.5B knowledge CPT left the SFT-free base at **24.97%**; two-stage SFT reached **27.88%** (3,229/11,582), only +0.28pp over V16. Format helped, but a much larger knowledge gap remains.
3. **EOS integrity is necessary but not sufficient.** After the first cleanup pass, every shard ended in EOS and there were no empty docs — yet `subject` still had **85.4% of documents hard-cut at 1,000–1,024 tokens** and 54% English-dominant. Round 2 dropped that bucket. The data contract now checks semantic completion and language mix, not only EOS/format.
4. **Two-pass corpus auditing changes the mixture.** Knowledge CPT unique pool: **3.226B → 2.149B (66.6% kept)**, after removing the legal/PII-heavy books sub-corpus, stitched code, table/exam fragments and unsafe web pages; wiki was rebuilt with extended reference-tail truncation, markup cleaning, t2s and dedup. The result still supports 0.8B training with every profile <1 pass (0.68 / 0.24 / 0.19).
5. **Evaluation independence is a first-class gate.** Exact/near/contain de-leak is now required: an earlier SFT mix contained 11 exact 610 rows and 1 fact-227 row, which were removed before the clean board was used. We also added a 50-item, 5-dimension pilot (knowledge / reasoning / safety / writing / product) to reveal failure modes that a single aggregate score hides.
6. **A new source must pass content QA, not just EOS checks.** CWT2.0-HQ's 0.25B new pool was dropped after a 20-doc sample surfaced a real court judgment with names/birth dates/addresses; old mnbvc was dropped after a second filter still left ~30% soft ads in a new sample. `new_encyclopedia` lost 0.9% of tokens to exam/personal-summary filtering; old code had license/password lines masked. No V19 bucket exceeds one pass (small buckets 0.07–0.13).
7. **Report the single-model score, not the family best.** External results were collected across different arms and prompts (C-Eval, GSM8K, MATH, MBPP, BFCL, IFEval, BBH); the table below is a diagnostic profile, not one checkpoint's scorecard.

Evidence: [`V16 CMMLU`](docs/bench/v16-cmmlu-20261221.md), [`round-2 wiki clean`](docs/data/cpt800m-round2-wiki-clean-20261221.md), [`clean/round-2 audit`](docs/data/cpt800m-clean-audit-knowledge-20261221.md).

## Evaluation suites
- **610 clean** — internal regression board (rules + semantic judge); current best V5 clean 330/361.
- **Small-model pilot 50** — 5 categories ×10: knowledge, reasoning, safety, writing, product; deterministic + rubric.
- **CMMLU full** — official 67 subjects, 11,582 test questions, zero-shot official prompt; `v14/v15/v16_cmmlu_full.jsonl` on 051.
- **External small sets** — CMMLU-335 subset and GSM8K first 100 used for quick comparisons; not a substitute for their full benchmarks.
- **HardBench / HardBench-tool / HardBench-code** — V11 results in [`docs/bench/v11-hardbench-20261217.md`](docs/bench/v11-hardbench-20261217.md).

## V19 knowledge CPT (2.5B, 2026-12-21→23)
- Training data on 002: `corpus-knowledge-cpt/cpt_v19_mix`; **2.5B sample weights** =
  new reasoning 698.8M + new English 467.8M + filtered encyclopedia 497.4M +
  old clean wiki 695.0M + old core code 80M + old math 30M + old en 20M + old multicode 11M.
- New data audits: OpenMathReasoning cot 698.8M (62,824 docs); FineWeb-Edu 467.8M (226,836 docs);
  new encyclopedia 497.4M (zh_edu 422.4M + zhwiki 79.1M; zhwiki only 0.079B was genuinely new); CWT 0.25B dropped for PII;
  old mnbvc dropped after residual soft-ad QA; code license/password lines masked.
- Training: raw 233k base → **step 245,716** (+12,716 steps), 196,608 tokens/step, lr 2e-5,
  warmup 200 (RELWARM 5e-6→2e-5), last 10% decay to 1e-6, 2×A800 at ~18.46k tok/s.
- Base CMMLU full: **2,892/11,582 = 24.97%**.
- Reports: [`V19 QA20`](docs/data/cpt-v19-qa20-20261221.md), [`encyclopedia filter`](docs/data/cpt-v19-encyclopedia-filter-20261221.md), [`mnbvc/code clean`](docs/data/cpt-v19-mnbvc-code-clean-20261221.md), [`new data`](docs/data/cpt-new-reasoning-20261221.md).

## V20 SFT data (2026-12-22)
- `002:/root/autodl-tmp/sft_v20/`:
  `stage1_general.jsonl` **201,257** rows; `stage2_cmmlu_official.jsonl` **12,977** rows;
  `unified.jsonl` **212,954** rows.
- New extras: IFEval/format **713** validated + old 297 = 1,010; function-signature code **500** (500/500 tests pass);
  ToolACE **4,800** tool samples (4,200 calls + 600 no-call; BFCL v3 simple overlap 0).
- SFT-1: 1,500 steps, lr 1e-6; SFT-2: 1,200 steps, lr 4e-7; SFT-3: 2,400 steps, lr 2e-7 (running).
- Reports: [`V20 SFT merged`](docs/sft/sft-v20-merged-20261222.md), [`V19 SFT CMMLU`](docs/sft/sft-v19-cmmlu-20261223.md).

## External diagnostic profile (family best-per-benchmark)
| Benchmark | Arm | Result |
|---|---|---:|
| C-Eval val 0-shot (1,346) | V16 | 349 (25.93%) |
| GSM8K full (1,319) | V15 | 180 (13.65%) |
| MATH-500 | V15 | 20 (4.00%) |
| MBPP sanitized (427) | V11 | 5 (1.17%) |
| BFCL v3 simple (400) | V11 | 246 (61.50%) |
| IFEval strict (541) | V16 | 49 (9.06%) |
| BBH fixed 540 | V15 | 129 (23.89%) |

These are different checkpoints/prompts, not one unified model. Details under `docs/bench/external-*.md`.

## Quick start
```bash
python -m pytest -q

# CPT continuation (config-1_5b.yaml; flags in the launch notes)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2_smoke.py \
  --config config-1_5b.yaml --micro 3 --seq 4096 --accum 8 \
  --out /path/to/ckpt --tokens 45.825e9 --stages 0.75,0.90 --lr 1e-4 --mix '{}'
```

## Documentation
- Boards: [`board_merged.png`](docs/bench/board_merged.png) / [`board_merged.json`](docs/bench/board_merged.json); [`v5 clean 610`](docs/bench/board610_v5clean_20261217.md)
- CMMLU: [`V14`](docs/bench/v14-bench-sft-20261221.md), [`V15`](docs/bench/v15-cmmlu-20261221.md), [`V16`](docs/bench/v16-cmmlu-20261221.md), [`V19 SFT`](docs/sft/sft-v19-cmmlu-20261223.md)
- Pilot: [`smallmodel-pilot-v1`](docs/bench/smallmodel-pilot-v1/README.md)
- HardBench: [`v11-hardbench-20261217.md`](docs/bench/v11-hardbench-20261217.md)
- Corpus: [`V19 QA20`](docs/data/cpt-v19-qa20-20261221.md), [`V19 data clean`](docs/data/cpt-v19-mnbvc-code-clean-20261221.md), [`cpt800m-clean-20261221.md`](docs/data/cpt800m-clean-20261221.md), [`cpt800m-round2-wiki-clean-20261221.md`](docs/data/cpt800m-round2-wiki-clean-20261221.md)
- SFT: [`V20 data merged`](docs/sft/sft-v20-merged-20261222.md), [`V19 CMMLU result`](docs/sft/sft-v19-cmmlu-20261223.md)
- Ledger: [`SFT账本-20261216.md`](docs/sft/SFT账本-20261216.md); model card [`MODEL_CARD.md`](docs/MODEL_CARD.md)
- Deployment: [`docs/deploy/k8s.md`](docs/deploy/k8s.md)
- Earlier history (preserved): [`_archive-README-20261221.md`](docs/_archive-README-20261221.md), [`_archive-README-20261221.zh.md`](docs/_archive-README-20261221.zh.md)

## Repository layout
```
ops/train/      CPT and SFT trainers, sampler, corpus pipeline
ops/eval/       610 / HardBench / CMMLU / code-exec runners
ops/bench/      board builders, judges, tests
ops/serve/      OpenAI-compatible adapter and local chat page
ops/deploy/     Dockerfile.serve, k8s manifests
models/         GPT-500, 1.5B modern decoder, paged attention
research/       pretraining experiments
docs/           data audits, SFT ledgers, bench boards, runbooks
paper/          paper.tex
tests/          unit tests
```

## Licence
See [`LICENSE`](LICENSE). Model weights and data artefacts are produced by this repository; third-party evaluation models retain their own licences.

## Acknowledgements
This project is a human–AI collaboration: 夜神月GSK set the direction and evaluation criteria; the DeepSeek Agent handled training, evaluation, data audits and engineering execution. Both sides keep the same rule: verify before training.
