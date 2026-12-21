# Laniakea-1.5B — a 1.5B Transformer trained from scratch

A 1.51B-parameter modern decoder (d=2304, 28 layers, 16 heads, 4 KV heads, SwiGLU 5120,
RoPE, QK-norm, tied embeddings, 4096-token context), trained from scratch on 2×A800.
中文版见 [`README.zh.md`](README.zh.md)。

## Current status — 2026-12-21

| | |
|---|---|
| **Base / CPT** | 233k base `ckpt_a3_233000.pt`; raw 610 rule 316 / semantic 346. A new 0.8B knowledge-CPT run is prepared on 002. |
| **Best clean SFT** | **V5 clean**: 610 clean **rule 330 / semantic 361**; small-model pilot **24/50**; GSM8K-100 **15%**; newbench 21/80. |
| **Code / tool arm** | **V11 HardBench**: HardBench v1 **37/90**; tool arith **22/30**, table **10/10**; code correct 8/30, execution 30/30; 610 317/348. |
| **Story arm** | **V7d**: story judge **1.20/5** (best story arm). |
| **CMMLU full test** | **V16 = 3,197 / 11,582 (27.60%)** — V14 2,916 (25.18%), V15 2,934 (25.33%). Target 40% is in progress. |
| **Small-model pilot 50** | V5 clean 24/50; V11 27/50; V7d 23/50. CMMLU-335: 91/90/90; GSM8K-100: 15% / 12% / 19%. |
| **Knowledge CPT data** | `002:/root/autodl-tmp/corpus-knowledge-cpt/cpt800m_round2` — **2.149B unique tokens** after two cleaning passes; 800M sample weights: wiki 480M (60%), mnbvc 200M (25%), code 120M (15%); EOS verified. |
| **Release** | No HF release yet. V5 clean is the clean short-answer/compliance candidate. |

> 2026-12-21 updates: CMMLU switched to the official full test-set 0-shot protocol (11,582 questions);
> V16 adds official prompt-format SFT; knowledge-CPT corpus went through two independent audit + cleaning rounds.
> Full per-run ledgers: [`docs/sft/SFT账本-20261216.md`](docs/sft/SFT账本-20261216.md).

## What the model is good at today
- **Clean short Chinese answers / compliance** — V5 clean (610 clean 330 rule / 361 semantic).
- **Code and tool calling** — V11 HardBench (37/90; tool arithmetic/table, executable code).
- **Story / creative** — V7d (story judge 1.20/5).
- **CMMLU** — V16 27.60% on the official full test; ongoing knowledge-CPT work targets 40%.
- **Instruction following / JSON / product tasks** — pilot 50 product dimension 6–8/10 across arms.

## Selected technical findings (conference notes)

These are the highest-signal findings from the 2026-12 run; the full historical run log is in the archive.

1. **The evaluation ruler is part of the result.** For the same V14 checkpoint, a 335-question CMMLU subset gave 29.0%, while the official 11,582-question zero-shot test gave **25.18%** — a 3.8-point gap. We now treat the full official protocol as the reference and use subsets only as smoke tests.
2. **Prompt-format alignment helps CMMLU; knowledge CPT is still needed for 40%.** V14 → V15 (10k generated MCQ SFT): 25.18% → 25.33% (+0.15pp). V15 → V16 (same MCQ re-formatted to the official zero-shot template, 1,200 steps): **25.33% → 27.60% (+2.27pp, +263 questions)**. Format mattered more than raw MCQ volume; the remaining gap to 40% is a knowledge problem.
3. **EOS integrity is necessary but not sufficient.** After the first cleanup pass, every shard ended in EOS and there were no empty docs — yet `subject` still had **85.4% of documents hard-cut at 1,000–1,024 tokens** and 54% English-dominant. Round 2 dropped that bucket. The data contract now checks semantic completion and language mix, not only EOS/format.
4. **Two-pass corpus auditing changes the mixture.** Knowledge CPT unique pool: **3.226B → 2.149B (66.6% kept)**, after removing the legal/PII-heavy books sub-corpus, stitched code, table/exam fragments and unsafe web pages; wiki was rebuilt with extended reference-tail truncation, markup cleaning, t2s and dedup. The result still supports 0.8B training with every profile <1 pass (0.68 / 0.24 / 0.19).
5. **Evaluation independence is a first-class gate.** Exact/near/contain de-leak is now required: an earlier SFT mix contained 11 exact 610 rows and 1 fact-227 row, which were removed before the clean board was used. We also added a 50-item, 5-dimension pilot (knowledge / reasoning / safety / writing / product) to reveal failure modes that a single aggregate score hides.

Evidence: [`V16 CMMLU`](docs/bench/v16-cmmlu-20261221.md), [`round-2 wiki clean`](docs/data/cpt800m-round2-wiki-clean-20261221.md), [`clean/round-2 audit`](docs/data/cpt800m-clean-audit-knowledge-20261221.md).

## Evaluation suites
- **610 clean** — internal regression board (rules + semantic judge); current best V5 clean 330/361.
- **Small-model pilot 50** — 5 categories ×10: knowledge, reasoning, safety, writing, product; deterministic + rubric.
- **CMMLU full** — official 67 subjects, 11,582 test questions, zero-shot official prompt; `v14/v15/v16_cmmlu_full.jsonl` on 051.
- **External small sets** — CMMLU-335 subset and GSM8K first 100 used for quick comparisons; not a substitute for their full benchmarks.
- **HardBench / HardBench-tool / HardBench-code** — V11 results in [`docs/bench/v11-hardbench-20261217.md`](docs/bench/v11-hardbench-20261217.md).

## Knowledge CPT data (2026-12-21)
- `cpt800m_round2` on 002: **wiki 701.4M tokens / 787,581 docs; mnbvc 827.5M / 1,426,253 docs; code 619.7M / 615,352 docs** → **2.149B unique tokens**.
- 800M training budget: wiki 480M (60%) / mnbvc 200M (25%) / code 120M (15%); all <1 pass.
- Two independent audit rounds removed legal/PII books, stitched code, table/exam fragments, ads and unsafe web pages; wiki was rebuilt with extended reference-tail truncation, markup cleaning, t2s and dedup.
- Reports: [`cpt800m-clean-20261221.md`](docs/data/cpt800m-clean-20261221.md) and [`cpt800m-round2-wiki-clean-20261221.md`](docs/data/cpt800m-round2-wiki-clean-20261221.md).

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
- CMMLU: [`V14`](docs/bench/v14-bench-sft-20261221.md), [`V15`](docs/bench/v15-cmmlu-20261221.md), [`V16`](docs/bench/v16-cmmlu-20261221.md)
- Pilot: [`smallmodel-pilot-v1`](docs/bench/smallmodel-pilot-v1/README.md)
- HardBench: [`v11-hardbench-20261217.md`](docs/bench/v11-hardbench-20261217.md)
- Corpus: [`cpt800m-clean-20261221.md`](docs/data/cpt800m-clean-20261221.md), [`cpt800m-round2-wiki-clean-20261221.md`](docs/data/cpt800m-round2-wiki-clean-20261221.md)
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
