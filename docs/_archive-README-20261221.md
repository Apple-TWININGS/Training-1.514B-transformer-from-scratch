# Laniakea-1.5B — a 1.5B Transformer trained from scratch

A 1.51B-parameter modern decoder (d=2304, 28 layers, 16 heads, 4 KV heads, SwiGLU 5120,
RoPE, QK-norm, tied embeddings, 4096-token context) trained from scratch on two A800s,
and used as the model layer of an OSS risk/compliance audit chat product. English is the
primary README; 中文版见 [`README.zh.md`](README.zh.md).

## Current status — 2026-12-17

| | |
|---|---|
| **Base / CPT** | 002 training stopped at **step 233,070 / 233,078** (missing legacy shard `k12__zhwiki_clean__zhwiki_p0_0024.clean.bin`); **latest = 233,000 / 45.81B tokens** saved and backed up; final 233,078 was not produced. No NaN/gnorm/disk issue; last-500 mean loss 2.04–2.09, every bucket still sampled in the last 5k steps. 002 is now CPU-only. |
| **Best clean SFT arm** | **V5 clean** `ckpt_sft_233000_v5_style80_deleak.pt` (md5 `f081c7a6996b4e83ab15733a7654528f`): base 233,000; `mix_v7_deleak` 195,266 + `fact_fix_v2` 1,000 = 196,266 rows; style80 weights; 1,500 steps lr 1e-6. **610 clean rule 330 / semantic 361; newbench 21/80 helpful 1.75; open20 median 61; open20-v2 6/22 helpful 1.50.** 610 exact/near/contain cleared → 610 is independent again. |
| **Other SFT evidence** | raw228.5k 610 341/312, newbench 21/80; style80@228.5k 343/311, **fact-227 35.7%**, newbench 17/80; V7@216.5k 343/310; v6@223k 340/327; ctV3 338/316 (tool 48/125); SFT224.5k 339/303 (long 153.5 chars, fact 52.4%); v4@233k 610-contaminated, newbench 19/80. Long-arm attempts v1/v2/v3 failed (open20 median 51.5/78/73) and were removed. |
| **Known gaps** | Short answers (open20 median 61 chars); newbench reasoning 0/10, code 1/10, tool 2/10, knowledge 2/10 (raw 4/10); long-answer unsolved; clean fact-227 not yet re-run; 610/newbench are self-built. |
| **610 boards** | Latest **610 leaderboard** (V5 clean 361 added): [`board_merged.png`](docs/bench/board_merged.png) / [`board_merged.json`](docs/bench/board_merged.json) / [`board610_semantic.png`](docs/bench/board610_semantic.png); clean summary: [`board610_v5clean_20261217.md`](docs/bench/board610_v5clean_20261217.md). small-model board: [`board610_small.png`](docs/bench/board610_small.png) / [`.json`](docs/bench/board610_small.json) (Qwen3-1.7B 480 #1 added; V5 clean 376 #4; Qwen3.5-0.8B not added). |
| **Ops / cleanup (12-16)** | 051 removed failed long arms and superseded bases/arms; **95G free**. Middleware still serves style80 (PID 1987). V5 clean cold backup **done** at 049 `/root/autodl-tmp/cold20261212/sft_v5_clean_233000.pt` (md5 `f081c7a6…`, 00:47:36); **E copy done and md5-verified** at `E:\\checkpoint\\oss-v5-clean\\` (md5 `f081c7a6…`, 6,054,635,195 bytes). 049 cold base = step 231,750 (md5 `1831ba23…`). |
| **HF release** | **Not yet released.** V5 clean is a clean short-answer/compliance candidate; require clean fact-227 + safety/red-team, HF-format/GGUF export, model card/license. The 陈深 persona arm (story/jokes/EQ/code/persona) is trained v6→v6e from the E: corpus, but still fails identity/relation/boundary tests; v6e is the normal-data version (no touch prompts in train/eval); not production-ready. |

> Historical sections below (2026-11 → 2026-12-16) preserve the run log. Where they say
> "running", "ETA 233,078", or quote old arms, treat them as archived; use the table above,
> [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), and [`docs/sft/SFT账本-20261216.md`](docs/sft/SFT账本-20261216.md) for current numbers.

### Cleaning the anneal corpus (2026-12-09 → 12-10)

The 2026-12-09 audit of `code18d` found noise that the earlier cross-bucket audits had missed:

- **Within-bucket duplication was not checked before** — `replay_math` looked like 65% retained;
  measuring again showed **within-bucket duplicate rate 0.1%** (the drop was **cross-bucket
  overlap, 24.5% of docs**, mostly against `replay_en` / `new_zh`), plus license headers and
  short documents. Lesson: audits must report **both** within-bucket and cross-bucket dedup.
- `replay_math` also contained **English Wikipedia / census passages** mixed into the math CoT;
  a math-content filter (digits ≥3 and math markers, drop "Passage:/households/census") keeps
  98.65% and removes 55k non-math docs.
- `code_exec` (9,265 rows) is **all English ICPC/CodeChef competitive-programming problems**, not
  function-level tasks; `translation` (2,175 rows) is subtitle + legal-text mixture with dirty
  alignment; `tool_call` has **no negative samples** ("question does not need a tool"). These are
  the three root causes behind the "code collapse / compliance→Understandable / explain-then-days"
  failures, written up in [`docs/sft/V8-数据修正清单-20261209.md`](docs/sft/V8-数据修正清单-20261209.md).

Cleaned corpus (002): 33 buckets, pool 5.04B, **same anneal weights as before (code 17.44%)**,
duplicates/license/boilerplate/short docs removed and `replay_math` math-filtered. The switch
happened at the 211,750 save with **zero step loss**; per-bucket loss re-baselined (replay_code
2.13→2.36, replay_math 2.34→2.04, ALL 2.27→2.29 — a distribution reset, not a regression).

## 2026-12-13: long-answer rework + fact gate

| item | result |
|---|---|
| **v6 arm** (223k old base + mix_v6, 1,500 steps) | **610 rule 327 / semantic 340** (new best) |
| Median answer length | **82 chars** (was 50-58, +60%) |
| Dims | knowledge 68 · safety 42 · domain 83 · translation 23 · agent 39 · code 6 |
| SFT data cleaning | 39,458 factual rows fully checked; wrong ones rewritten and re-verified |
| Fact gate | **full-population error rate must be <=1% before training** (samples do not count) |
| **610-long v1** | 364 items rewritten to structured long answers; tool_125 stays short |
| New base | 219.5k (fixed3 corpus) ready; v6b will retrain on it |

- Model card: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)
- 610-long set: [`docs/bench/610-long-v1/`](docs/bench/610-long-v1/)
- 12/14 runbook: [`docs/train/12-14-runbook.md`](docs/train/12-14-runbook.md)
- Fact pipeline: `ops/sft/_audit_sft_facts.py` / `_filter_sft_facts.py` / `_full_gate.py` / `_gen_long_answers.py`

> Note: 223k is the **old anneal base** (old corpus); 219.5k is the fixed3 base. v6 validates
> the long-answer direction; v6b is the official arm on the new base.


> **Naming note (2026-12-14)**: the "1b" in `ops/train/_train_1b_v2_smoke.py` is a legacy name from the early 1B prototype;
> the actual model is **1,513,627,776 params (1.5B)**, defined by `config-1_5b.yaml` (d=2304, L=28, H=16, KV=4, hidden=5120, vocab=65536).
> Similar legacy names: `ckpt_v7_full` ("v7" is an experiment id, not 7B), `corpus-v20/v21` (corpus revisions), `ckpt_a3` (anneal experiment id).
> Old scripts are not renamed while training is live; new code uses `train_1p5b_*.py`.

## 2026-12-14: base switch (codetool) + fixed6 mix + unified fact metric

### Current run
| item | value |
|---|---|
| base | **codetool** (205.5k + 0.5B code CPT, raw 610 = 305) |
| resume | step 208,000 (40.89B tokens) |
| target | **233,078** (25,078 steps, ~63 h) |
| corpus | fixed6 (13 buckets) |
| ETA | **2026-12-16 afternoon** |

### fixed6 mix
| bucket | weight | pool | epoch |
|---|---:|---:|---:|
| new_zh | 30.3% | 4.51B | 0.33 |
| new_encyclopedia | 18.0% | 2.20B | 0.40 |
| replay_code | 7.2% | 816M | 0.44 |
| misc_behavior | 6.5% | 968M | 0.33 |
| misc_cn_edu | 6.3% | 210M | 1.48 |
| misc_math | 6.3% | 1.48B | 0.21 |
| replay_en | 5.0% | 12.5B | 0.02 |
| extra_multilang_code | 4.5% | 610M | 0.36 |
| new_foreign_en | 4.0% | 682M | 0.29 |
| code_pairs | 3.6% | 206M | 0.86 |
| new_zh_mnbvc | 3.0% | 940M | 0.16 |
| new_foreign_code | 2.7% | 705M | 0.19 |
| misc_domain | 2.6% | 98M | 1.31 |

Behavior + education buckets are 12.8% to restore instruction ability; encyclopedia is cut to 18%.

### Why the switch
| base | raw 610 | K87 | D140 | K+D227 | 4-gram rep |
|---|---:|---:|---:|---:|---:|
| 223k | 310 | 27.6% | 40.7% | 35.7% | 1.4% |
| codetool | 305 | 34.5% | 40.7% | 38.3% | 1.5% |
| 220k | 214 | 33.3% | 86.4% | 66.1% | 8.4% |
| 222.75k | 200 | 43.7% | 81.4% | 67.0% | — |

223k had EOS-truncated wiki and a corrupted code bucket; fixed3 checkpoints (220k/222.75k) degrade monotonically (repetition 8.4%, behavior collapse). codetool has a clean 0.5B code CPT and comparable facts.

### Unified fact metric (227 items, no sampling)
Knowledge 87 + domain 140, judged strictly for factual errors: base223 35.7%, codetool 38.3%, v6 55.9%, ctV3 43.6%. Errors concentrate in **domain** questions; SFT improves knowledge but worsens domain (60-67%).

### External benchmarks
C-Eval 0-shot ≈ 25% (chance), ARC-C acc_norm 26.6-28.1%, TruthfulQA 37.7-40.5%. The model lacks MCQ formatting; add format SFT before citing these.

### Open-ended sanity set
20 prompts (meaning of existence / philosophy / applied math / Tsinghua-PKU): both v6 and ctV3 fail badly (fabrication vs repetition). The 610 score overstates open-ended ability.

### RAG
Local BM25 index (55,238 chunks; regulations/policies/cases/contracts). 5/5 policy questions retrieved the correct document with citations.

### Delivery gates
raw 610 ≥ 300 · post-SFT 610 ≥ 335 · fact ≤ 45% · safety refusals verified · no repetition in open QA.

## 2026-12-15: 216.5k frozen-base SFT experiments, RAG findings, safety gate, small board

| item | result |
|---|---|
| raw frozen 216.5k (`snap_freeze_216500.pt`) | 610 rule 281 / semantic **313**; fact-227 **47.1%** (K 31.0 / D 57.1) |
| SFT **mix_v7** @216.5k (1500 steps, lr 1e-6, 6.05G ckpt) | 610 rule 310 / semantic **343**; fact-227 **59.0%** (K 37.9 / D 72.1); open20 still fabricates; safety 35/49 → gate 47/49 |
| SFT **ctV3-uniform** control @216.5k | 610 semantic **338**; fact **59.5%**; open20 shorter but still wrong; safety 37/49 → gate 44/49 |
| SFT **mix_v7** @224.5k (051; 1500 steps, lr 1e-6) | 610 rule 303 / semantic **339** (raw 224.5k 295/325); fact-227 error **52.4%** (K 37.9 / D 61.4; raw 47.6%); open20 median 154 chars / 4-gram rep 0.043; small-board **350** (code lenient 19/25) |
| SFT **mix_v7 + fact_fix(40)** @224.5k (051; 1500 steps, fact_fix 10.9% sampled) | 610 rule 303 / semantic **338** (500 sem **268**); fact-227 error **46.7%** (K 40.2 / D 50.7; raw 47.6%, SFT224.5k 52.4%) — first SFT arm better than raw overall, domain error 61.4→50.7; open20 median 80 chars/rep 0.025; open20-v2 LLM judge fact_ok 6/22 vs 2/22 baseline. **Leakage**: mix_v7 has 11 exact 610 questions + 1 exact fact227 question, so absolute 610/fact227 scores are contaminated; see `docs/sft/sft_leakage_mixv7-20261215.md` |
| mix_v7 data | dedup of mix_v6.factdouble (193,359 rows) + open_chat 4k; long×1, law/domain×0.3, safety_reason/refusal×2, open_chat×3; weighted shares: open 10.1%, long 7.7%, law/domain 6.2%, safety 13.7% |
| Factuality lesson | both SFT arms on the mid-training 216.5k base land at ~59% fact error vs raw 47.1% → the unannealed base (lr 9e-5) is the main driver; 216.5k is a recipe lab, not a delivery base |
| RAG full-610 | v6 301 (raw 340), ctV3 295 (raw 338): forcing "answer from docs + cite" over all 610 collapses safety (v6 41→11 rule) and code/creative/translation; domain moved ± (semantic v6 83→90, ctV3 82→74) |
| RAG fix (verified on 019) | gate retrieval to domain intent + BM25 top-score ≥25 & idf coverage ≥0.20 (calibrated to 019 index; **32/610** questions use RAG); non-domain questions keep the plain prompt. Semantic domain: **v6 83→88 (+5), ctV3 82→89 (+7)**; safety no longer collapses (v6 43, ctV3 40; full RAG was 11/13); rule totals 321/315; non-domain answers unchanged (remaining diffs are semantic-judge run noise) |
| GRPO first run (019) | 120 steps on `ckpt_sft_216500_v7.pt` (55 eligible prompts from a 234-question pass-rate slice; G=8, 4 prompts/step, 9–10 s/step): ckpt `ckpt_grpo_v7_exp.pt` (md5 `5a66a47d…`); train reward 0.44–0.91 (first-5 mean 0.711, last-5 0.668 — no clear trend); holdout/610 eval pending GPU |
| Safety gate (`D:\My Works\oss_compliance_hub`) | L1 crisis (`safety_gate.py`) → L2 risk moderator (`risk_moderator.py`, `risk_clf_v3.pkl`) → L3 output gate; on the 49 safety questions: blocks **38/49**, **0/561** false blocks; safety with gate: v6 46, ctV3 45, raw216.5k 45, V7 47 |
| Small board changes | code dim is lenient (`ast-parse + function name` OR semantic pass; `code_judge`/`code_strict` recorded); OSS keeps 5 arms (v6 355 / V7 354 / SFT224.5k 350 / ctV3 347 / mixv5 342); three 223k arms removed; figure compacted to 1972×850 for slides |
| Ops from 03:00 audit | guard v5 fixes gnorm-spike state read (`_guard_gnorm_step` was empty); watcher now tails `_a3_codetool.log`; 049 cold backup refreshed to step 217,500 (md5 `6c2cf7b6…`); stale 11-day datasets process killed |

## SFT ladder on the live CPT base (V1–V7)

| arm | base | mix | steps / lr | 610 rule | 610 semantic | K12-200 | calc-210 | workflow (strict) |
|---|---|---|---|---:|---:|---:|---:|---:|
| V2 | 200,750 | core 72k + calc 25k + agent 7k | 1500 / 1e-6 | — | — | 14.1% | **21.9%** | 0/20 |
| **V3** | 205k | core 72k + safety 9k + law 20k + calc 20k + agent 8k | 1500 / 1e-6 | **293** | **313** | **17.1%** | 18.1% | 0/20 |
| V4 | 205k | V3 + calc 30k + agent 12k | 1500 / 1e-6 | 287 | 303 | 16.1% | 19.0% | 1/20 |
| V7 | 205k | V4 + real tool data (18k, deduped) + translation | 1500 / 1e-6 | 288 | 305 | **17.1%** | **20.0%** | 0/20 |
| V6 | 205k | tool-heavy "patch" data (later found to be a full ladder dump) | 1200 / 5e-7 | 259 | 271 | 15.1% | 10.0% | 0/20 |
| V5 | 200,750 | V4 recipe + code/translation | 1200 / 5e-7 | 255 | 266 | 14.1% | 15.7% | 0/20 |

Two samples of 20 questions each (610 slice and new long-answer prompts) are in
[`docs/bench/arm-probe-v3-v7-20261209.md`](docs/bench/arm-probe-v3-v7-20261209.md) and
[`docs/bench/longqa-v3-v7-20261209.md`](docs/bench/longqa-v3-v7-20261209.md). Both arms answer
long (median 241–250 chars) but hallucinate on copyleft, contract law, Transformer math and
multi-step reasoning — the V8 data fixes target exactly these.

## Code experiment on 051 (completed 2026-12-12)

Purpose: answer "can a pure-code CPT repair the code dimension?" without touching 002.
**The 0.5B pilot is done.**

| | |
|---|---|
| Corpus | `corpus-codetool-2b-clean`: code 49% (replay 30 / foreign 17 / project 2), agent_traj 6%, table_rag 6%, replay_zh 11%, new_zh 10%, replay_en 6%, math 8%, encyclopedia 4% — 4.76B pool |
| Actual | 0.5B tokens (budget 40.9B − seen 40.40B), lr 1e-5, warmup 3%, cosine → 0, single A800; artifact `ckpt_codetool/latest.pt` |
| **Result** | codetool base + V3 1,500 steps = **610 rule 316 / semantic 338** (ctV3; reproduced point-for-point on 2026-12-12) |
| Verdict | 0.5B code CPT works: code dim 5/25 and agent 48/125 are the best this project has |

## 2026-12-12 controlled matrix (new bases)

Same rulers, 019 single A800. 610 semantic is the headline column.

| arm | base | data | steps | 610 rule | 610 semantic | K12 |
|---|---|---|---:|---:|---:|---:|
| base (no SFT) | 203,750 | — | — | 186 | 198 | 17.1% |
| V3 only | 208,750 | V3 129k | 6,000 | 255 | 273 | 11.1% |
| full mix | 208,750 | mix_final3 170k | 6,000 | 251 | 271 | 15.6% |
| **full mix** | **223,000** | mix_final3 170k | 6,000 | **300** | **320** | **17.6%** |
| mix_v4 (safety/domain/English boosted) | 223,000 | mix_v4 208k | 1,500 | 304 | 315 | 14.9% |
| **ctV3 reproduction** | **codetool** | V3 129k | 1,500 | **316** | **338** | 17.1% |

1. **Pipeline is trustworthy**: ctV3's own base + V3 + 1,500 steps gives 338 (rule 316 matches too).
2. **The base is the main variable**: same data/steps, 208,750 → 271 vs 223,000 → 320 (+49).
3. **Gap located**: the 223k arm is only 18 points behind ctV3, almost all of it the agent dim (37 vs 48); knowledge 63=63, domain 85 vs 83, translation 19=19.

Final recipe for the 233,078 base: 0.5B code CPT (same mix as codetool) → mix_v5 1,500 steps, where mix_v5 maps 12,895 agent traces onto the eval schema (`read_file/list_dir/write_file/run_shell/calc/search/finish`) at ×2 weight; target 610 semantic ≥338, agent ≥45.

## Evaluation rulers (never mix)

> **Fixed metric since 2026-12-12: fact-error rate.** Every knowledge/domain answer judged correct is
> fact-checked; we record `checked / wrong / rate / fact-corrected score`. Current: ctV3 44.1%,
> mixv5 41.0%, combo 43.8%, V3-223k 47.8%, mixv4 46.0%, base (203,750) 35.6%, Qwen2.5-1.5B 16.7%.
> **Gate**: run `ops/sft/_audit_sft_facts.py` before training (>30% blocks the run), then
> `ops/bench/_judge610_factcheck.py --dims knowledge,domain` after training; every new arm on the
> board must carry this metric.



1. **Rule ruler** `dist/judge_v5` (`v5.6+patch+key1123b`, 0/1): `610 = v3(285, agent excluded) + tool_125 + supp_200`.
2. **Semantic ruler**: every rule failure re-judged by `deepseek-chat` (or cross-judged by GPT-6-Luna for same-family models).
3. **Execution judge for code** (`ops/bench/_judge610_codeexec.py`) with `docs/bench/code_tests.json`.

Current board top: DeepSeek-Flash **591** (GPT cross-judge), DeepSeek-v4-pro **590**, Kimi-K3 **590**,
Qwen4-MAX **588** (legacy), GPT-6-Astra **583**, 32B+OSS LoRA **574** (legacy), Gemini-4-Argon **567**
(legacy), GLM-5.3 / Qwen3-32B **566**, Claude-Opus-5.5 **564**.
Our arms: **V3 313, V7 305, V4 303, Legal 293, t2r 292, 305 291, 295 289, V6 271, V5 266**.

Legacy rows (only a total, no answer sheet anywhere) are marked in the board and are used as
trusted historical numbers: Qwen4-MAX, 32B+OSS LoRA, Gemini-4-Argon, Qwen2.5-1.5B LoRA,
MiniCPM5-1B, R1-Distill-7B.

## V8 plan (next SFT)

See [`docs/sft/V8-数据修正清单-20261209.md`](docs/sft/V8-数据修正清单-20261209.md). Target mix:
core 72k + safety 10k + law 15k + calc 30k + agent 8k + **code 6.5k (function-level + engineering,
execution-verified)** + **translation 4k (clean pairs + terminology table)** + **tool 19.5k
(with 2.5k negatives)**. Acceptance: 610 semantic ≥320, code ≥10/25, translation ≥20/30,
tool ≥45/125. Data generation runs in batched API calls (5 items/request, deepseek-flash only).

## Machines and operational contracts

| box | role | notes |
|---|---|---|
| **002** | CPT training (2×A800) | `V2_CORP` selects the corpus; swap only at a 250-step save; checkpoints every 250 steps (~18G) |
| **051** | SFT + experiments + eval (1×A800 80G) | `ops/train/_sft_from_ckpt_051.py`; corpus pulls from 002 over SSH keys |
| **019** | historical SFT/agent box | no GPU now; keeps old arms |
| **cold** | backup | `from051_arms_20261210` holds V3/V4/V7 with md5; `from002_*` holds historical arms |

Hard rules learned the hard way:

1. **Never mix rulers** in one table; every row carries a `judge_id`.
2. **Back up before delete** — deleting `v8.15` / soup arms once cost a day.
3. **A restart is only allowed on a fresh save**; switches are save-boundary watchers, not blind kills.
4. **Batch API work** (multiple items per request) and **never rerun a 610 twice** — a 30-day
   dashboard showed 10,302 requests / $38.48, much of it avoidable.
5. **Audit both within-bucket and cross-bucket duplication**, plus EOS and content filters.

## Quick start

```bash
# unit tests / smoke
python -m pytest -q

# reproduce the continuation run (full flags in the launch note)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2_smoke.py \
  --config config-1_5b.yaml --micro 3 --seq 4096 --accum 8 \
  --out /path/to/ckpt --tokens 45.825e9 --stages 0.75,0.90 --lr 1e-4 --mix '{}'
```

## Documentation

- Board: [`board_merged.png`](docs/bench/board_merged.png) / [`board_merged.json`](docs/bench/board_merged.json);
  provenance [`judge-provenance-20261204.md`](docs/bench/judge-provenance-20261204.md),
  [`DeepSeek重判-20261126.md`](docs/bench/DeepSeek重判-20261126.md)
- Corpus audits: [`anneal-code18d-audit-20261209.md`](docs/data/anneal-code18d-audit-20261209.md);
  ledgers [`v8i3-corpus-ledger-20261205.md`](docs/data/v8i3-corpus-ledger-20261205.md),
  [`v8h-corpus-ledger-20261205.md`](docs/data/v8h-corpus-ledger-20261205.md)
- SFT: [`V8-数据修正清单-20261209.md`](docs/sft/V8-数据修正清单-20261209.md),
  ledger [`SFT臂账本-20261205.md`](docs/sft/SFT臂账本-20261205.md),
  version ladder [`SFT版本阶梯-20261208-修正.xlsx`](docs/sft/SFT版本阶梯-20261208-修正.xlsx)
- Probes: [`arm-probe-v3-v7-20261209.md`](docs/bench/arm-probe-v3-v7-20261209.md),
  [`longqa-v3-v7-20261209.md`](docs/bench/longqa-v3-v7-20261209.md)
- Execution judge: [`ops/bench/_judge610_codeexec.py`](ops/bench/_judge610_codeexec.py),
  results [`docs/bench/codeexec-20261209.json`](docs/bench/codeexec-20261209.json)
- Historical README: [`docs/_archive-README-20261204.md`](docs/_archive-README-20261204.md)

## Licence

See [`LICENSE`](LICENSE). Model weights and data artefacts are produced by this repository;
third-party evaluation models retain their own licences.

## Latest — 2026-12-13 (morning)

- **New best SFT arm**: `OSS-1.5B-ctV3` = code-CPT base (`ckpt_codetool`, 0.5B code tokens on cleaned corpus) + V3 SFT recipe.
  610 **rule 316 / semantic 338**; code dim 5/25 under judge_v5 (execution judge since 2026-11-17: extract code → asserts from docs/bench/code_tests.json), 3/25 under the stricter standalone exec judge; K12 17.1%, calc 22.4%.
- Two follow-up arms, neither better: `ct_chatfix` (code base + 60k chatfix / 40k V3) = 301/324, code 3/25;
  `soupV3` (high-code soup arm + 800 steps V3) = 244/261, code 8/25.
- Code remains the weak dimension: the model often emits prose/pseudocode instead of an executable `def`.
  V8 code data (function-level, execution-verified) is being generated (target 6,000 rows, 1,700 done).
- Boards: [`board610_small.png`](docs/bench/board610_small.png) (13 rows, red = ours / purple = external),
  [`board_merged.png`](docs/bench/board_merged.png) (37 rows incl. API anchors),
  [`board610_small_nohallu.png`](docs/bench/board610_small_nohallu.png) (hallucination dim removed, totals over 596 —
  that dimension has no discriminative power: 0–7/14 for every model).
- 051 now also serves a local chat page on **:8766** (`serve_local_ui.py`, loads `sft_ct_v3.pt`), with `/chat`, `/ask`
  and OpenAI-compatible `/v1/chat/completions`; questions are punctuation-normalised because a missing `。` used to
  flip code questions into the safety template.
- Backups: `sft_ct_v3.pt` on cold box (md5 recorded) and `E:\checkpoint\sft_ct_v3.pt`.

### Stale code scores in the old ledger (2026-12-10 late check)

The high `code 22/25` numbers in `docs/bench/board610.json` for the 295-era soup/honest arms were produced by the
**old keyword/AST rubric** (`v5.6+patch+key1123b`). Re-judging the same answer sheets with the current judge_v5
(execution-based since 2026-11-17) gives:

| old arm | ledger (old rubric) | judge_v5 now |
|---|---:|---:|
| `sft_soup_chatfix-cs-6535` | 22 | **7/25** |
| `sft_honest-v2-b100-lr1e-6` | 22 | **9/25** |

So "old arms had much higher code" is a ruler artifact: under one ruler, our `ctV3` (5/25) and the old arms (7–9/25)
are within a few questions of each other, and none of them reaches 12/25. Only genuinely strong models
(Qwen2.5-1.5B 21/25, MiniCPM5 13/25, R1-1.5B 12/25) clear that bar. Code therefore still needs the V8
function-level data, not a different old recipe.

## Serving & deployment

The serving path was packaged and verified on 2026-11-24 on a local **kind v1.37** cluster — previously it had
never been containerised.

| artefact | what it is | status |
|---|---|---|
| `ops/deploy/Dockerfile.serve` | CPU inference image (~3.4 GB, torch CPU wheel), non-root, `HEALTHCHECK`, model lazy-loaded from `/models` | builds, runs |
| `ops/deploy/k8s/` | Deployment + Service + ConfigMap + CronJob (health probe) + Job (tokenizer smoke) + kustomization + kind config | `kubectl apply -k` → all objects Ready |
| `ops/serve/` | OpenAI-compatible adapter (`/v1/chat/completions`), constrained decoding, RAG, prompt-lookup | runnable on 051 (see `serve_local_ui.py`, port 8766) |

GPU device plugin and a PVC checkpoint mount are present in the manifests but commented out (kind has no GPU).
Runbook: [`docs/deploy/k8s.md`](docs/deploy/k8s.md). A GPU-side dev server is also kept on 051: `serve_local_ui.py`
loads an SFT checkpoint and exposes `/chat`, `/ask`, `/v1/chat/completions`.

## Repository layout

```
ops/train/      trainers: 1B CPT, SFT from checkpoint, sampler, corpus pipeline
ops/eval/       610 / 500 / hardbench / code-exec / long-form runners
ops/bench/      board builders (merged + small), judges, code execution tests
ops/serve/      OpenAI-compatible adapter and local chat page
ops/deploy/     Dockerfile.serve, k8s manifests (verified on kind)
models/         model implementation (GPT-500, 1.5B modern decoder, paged attention)
research/       pretraining experiments (250M/336M/500M), Muon/AdamW switches
docs/           data audits, SFT ledgers, bench boards, serving runbooks
paper/          paper.tex
tests/          unit tests
```

Full 2026-11-04 → 2026-12-04 history (including the K8s run, every sweep and every negative result) is preserved in
[`docs/_archive-README-20261204.md`](docs/_archive-README-20261204.md).

## Training quality assurance (checks A–E, since 2026-12-11)

After the 12/10 audit revealed the "cleaned" corpus was a head-200M truncated sample (no Wikipedia,
tiny buckets starved), every A-run launch must pass A–E; otherwise no launch.

- **A. Data contract**: manifest sha256 `429bb749…`, tokenizer sha256 `9315e7cd…`, Σweight = 6,356,495,232,
  35 profiles, wiki 1.46B tokens (0% markup residue), small buckets >=1 pass, code 2.34B (repo 1.52B
  cleaned + pairs 0.21B + multilang 0.61B), cross-bucket duplicate sampling 0% overlap, sampler selftest
  matches weights, EOS integrity checked.
- **B. Training robustness**: resume from 200,750 verified (step continuity, lr 1.0e-4), checkpoint load
  check, 3.7G VRAM headroom (OOM fallback `--micro 2 --accum 12`), 112G disk with <40G alert, 30-min monitor.
- **C. Signal validation**: held-out 200k wiki loss + 232-item probe at milestones 209,751 / 220,001 /
  233,078; full 610 only on the final base; no-go if held-out loss plateaus or probe gain <8pp.
- **D. Rollback**: 200,750 / 223,000 backups + auto milestone snapshots; failure falls back to the
  220,000 snapshot.
- **E. Reproducibility**: exact command, corpus version `v8ianneal-fixed2-20261211`, dedicated eval node.


## 2026-12-11 corpus incident and fix

The 12/10 audit found the "cleaned" annealing corpus was head-truncated by `LIMIT=200M/bucket`
(new_zh 4.51B→199.9M, replay_en 12.53B→199.2M, encyclopedia 2.72B→199.2M, **0 of 1.79B Chinese Wikipedia
made it in**). Loss looked healthy because the model memorised the 200M book sample; factual error rate was 44%.

Rebuilt as **fixed3** (35 buckets, 26.03B pool, sample weight 6,356,495,232 exact): Wikipedia 1,394.8M tokens
(1,187,765 docs), markup residue 0%, replay_code `ast` pass 0.33%→100%, code_pairs license 45.8%→0.07%,
books judgments 74%→~0%, replay_zh deduped (weight 0), plus 610M C++/Java/Go/Rust, 22 QA buckets zeroed.

A-run (200,750→233,078, 83h) restarted 12/11, ETA 12/14 evening, with lr/optimizer/symlink/token-id/sampling/
VRAM/disk checks (section A–E above).
## Acknowledgements

This project is a human–AI collaboration: 夜神月GSK set direction, guarded the evaluation criteria and made
the key trade-offs; the DeepSeek Agent handled training, evaluation, data audits and engineering execution.
Both sides held the same rule — verify before you train — and every change landed as a reproducible check.
