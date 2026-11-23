# Training a 1.5B Transformer from Scratch

> **English is the primary README.** 中文版：[`README.zh.md`](README.zh.md)


## Training curves

| ![](training_curve.png) |
|---|
| **Fig 1 — pretraining loss.** 400-step binned median with ±1σ band, plus per-language buckets (zh / en / code / math). The dashed line is the 93% annealing point (step 170,288). |

| ![](training_throughput.png) | ![](sft_ladder.png) |
|---|---|
| **Fig 2 — throughput.** Flat around 20k tok/s on 2×A800; the step near 148k is a restart. | **Fig 3 — SFT ladder, full view.** Left: 610 score with base % and data size × epochs. Middle: all 12 dimension **counts of passed items** (totals on the header). Right: what the training data actually contains (red = the block behind the low score), the delta versus the previous version, and the next change. |

Regenerate: `python ops/bench/_plot_training_curves.py`.


## Status — 2026-11-23 (**current**)

**Pretraining (box 002):** step **~153,300 / 183,105 ≈ 83.7%**, **30.1B tokens**, **21.5k tok/s**,
val **2.675**, zero alerts, **98GB** disk free. About 17,000 steps (~42 h) to the 93% annealing point.

**SFT (box 021):** **v8.15 = 233/610 (38.2%)** leads, then v8.14 231, v4 218, soft_v5 216, v8.10 207.
**v8.16 is training** on the newest base `base83.3p.pt` (83.3%) with a four-point recipe
(english ×2, code_exec ×2, html/2, tool +5k) plus 1,700 remediation rows and a cleaned conversation
block (167 derisive-laughter pairs removed, 2,819 filler "haha" trimmed, 40 empathy exemplars added).
365k rows · 111M tokens · 27,119 steps · ETA ≈ 12:40.

**Judge & leaderboard:** two ruler upgrades landed today — the 2026-11-22 patch (short-answer
privilege removed, paraphrase accepted) and the **2026-11-23 answer-key repair** (134 items widened
with equivalent phrasings, 3 defective checks fixed: a bare "能" that accepted both polarities, a
numeric item keyed on the wrong number, and a sequencing item without an order constraint).
Board: **`docs/bench/board610-v2.xlsx`**; charts `board610.png` / `board610_small.png`;
interactive `board610.html`. Held-out 100 items stay out of all training data.

## Leaderboard — 610-item suite (updated 2026-11-22)

Full-pipeline scores on the 610-item suite (v3 285 + tool 125 + supplement 200), judge **v5.6**.
Domain items (140 of the 610) are reported separately because our own SFT data deliberately
excludes that business line. Numbers below are v5.6; the 2026-11-22 judge patch moves totals by ±6.
Spreadsheet with per-dimension columns, dual 610 / 470 ranks and the strict-re-judge column:
**`docs/bench/board610-v2.xlsx`**. Held-out 100 items (never in training): `docs/bench/heldout100.json`.

| # | Model | 610 | Domain/140 |
|---|---|---|---|
| 1 | deepseek-flash | 532 | 126 |
| 2 | Kimi-K3 | 531 | 131 |
| 3 | Claude-Opus-5.5 | 519 | 130 |
| 4 | DeepSeek-v4-pro | 519 | 128 |
| 5 | GLM-5.3 | 517 | 126 |
| 6 | GPT-6-Astra | 514 | 123 |
| 7 | Gemini-3.8-Flash | 488 | 128 |
| 8 | Grok-4.7 | 465 | 124 |
| 9 | Qwen3.6-35B-A3B | 448 | 127 |
| 10 | Qwen3-1.7B | 403 | 97 |
| 11 | Qwen2.5-1.5B-Instruct | 397 | 97 |
| 12 | Qwen3.5-0.8B-Instruct | 366 | 90 |
| 13 | Qwen2.5-0.5B-Instruct | 355 | 82 |
| 14 | Qwen3-0.6B | 354 | 70 |
| 15 | MiniCPM-1B-sft | 325 | 72 |
| 16 | MiniCPM4-0.5B | 308 | 65 |
| 17 | R1-Distill-7B | 244 | 72 |
| 18 | Hunyuan-0.5B | 237 | 67 |
| 19 | **v8.15** | 233 | 56 |
| 20 | **v8.14** | 231 | 52 |
| 21 | v4 | 218 | 30 |
| 22 | soft_v5 | 216 | 33 |
| 23 | v8.10 | 207 | 39 |
| 25 | v6d | 206 | 31 |
| 26 | v7b | 205 | 36 |
| 27 | v6d_50 | 202 | 30 |
| 28 | v8.3+补课 | 202 | 27 |
| 30 | v4plus | 199 | 32 |
| 31 | v5 | 198 | 29 |
| 32 | v8.12 | 197 | 48 |
| 33 | v8.3 | 197 | 40 |
| 34 | v8.13 | 194 | 39 |
| 35 | v8.4(60%) | 187 | 38 |
| 36 | v6b | 184 | 32 |
| 37 | soft_v4 | 184 | 31 |
| 38 | v6 | 180 | 33 |
| 39 | v8.8(60%) | 178 | 30 |
| 42 | v8.9 | 175 | 25 |
| 43 | demo_v5 | 165 | 23 |


> **English is the primary README.** 中文版：[`README.zh.md`](README.zh.md)

## Status — morning of 2026-11-23 (**current**)

> Everything below the "Status (2026-11-21 20:00)" line is kept for history; the numbers here replace it.

**Pretraining (box 002, 2×A800):** step **~152,900 / 183,105 ≈ 83.5%**, **30.1B tokens**,
**21.4k tok/s**, val **2.675** (129k protocol), zero alerts, **98GB** disk free.
About 17,400 steps (~43 h) to the 93% annealing point (step 170,288). When it lands we take the
snapshot and report it — the next step is up to you.

**SFT (box 021):** **v8.15 = 233/610 (38.2%)** is the current best, followed by v8.14 231, v4 218,
soft_v5 216 and v8.10 207 (all rows re-judged with the 2026-11-22 patch, so they are comparable).
**v8.16 is training now** on the newest base **`base83.3p.pt`** (step 152,500 = 83.3%): the recipe
doubles english and code_exec, halves html/css/js, adds 5k tool rows and 1,700 remediation rows
(reasoning / creative / anti-hallucination / format / safety / time / assert-style code).
365k rows · 111M tokens · 2 epochs = 27,124 steps · ETA ≈ 13:00.

**Judge & leaderboard:** every row re-judged with the patched ruler (short-answer privilege removed, paraphrase
accepted) plus the **2026-11-23 answer-key repair** (134 items widened, 3 broken checks fixed). Board: **`docs/bench/board610-v2.xlsx`** (610-only, plus a domain column and
O1–O21 ids); charts `board610.png` / `board610_small.png`; interactive `board610.html`.
Held-out 100 items (`docs/bench/heldout100.json`) stay out of all training data.

## Leaderboard — 610-item suite (updated 2026-11-22)

Full-pipeline scores on the 610-item suite (v3 285 + tool 125 + supplement 200), judge **v5.6**.
Domain items (140 of the 610) are reported separately because our own SFT data deliberately
excludes that business line. Numbers below are v5.6; the 2026-11-22 judge patch moves totals by ±6.
Spreadsheet with per-dimension columns, dual 610 / 470 ranks and the strict-re-judge column:
**`docs/bench/board610-v2.xlsx`**. Held-out 100 items (never in training): `docs/bench/heldout100.json`.

| # | Model | 610 | Domain/140 |
|---|---|---|---|
| 1 | deepseek-flash | 532 | 126 |
| 2 | Kimi-K3 | 529 | 131 |
| 3 | DeepSeek-v4-pro | 517 | 128 |
| 4 | Claude-Opus-5.5 | 516 | 130 |
| 5 | GLM-5.3 | 513 | 126 |
| 6 | GPT-6-Astra | 509 | 123 |
| 7 | Gemini-3.8-Flash | 487 | 128 |
| 8 | Grok-4.7 | 461 | 124 |
| 9 | Qwen3.6-35B-A3B | 444 | 127 |
| 10 | Qwen3-1.7B | 399 | 97 |
| 11 | Qwen2.5-1.5B-Instruct | 394 | 97 |
| 12 | Qwen3.5-0.8B-Instruct | 363 | 90 |
| 13 | Qwen3-0.6B | 351 | 70 |
| 14 | Qwen2.5-0.5B-Instruct | 350 | 82 |
| 15 | MiniCPM-1B-sft | 323 | 72 |
| 16 | MiniCPM4-0.5B | 304 | 65 |
| 17 | R1-Distill-7B | 238 | 72 |
| 18 | Hunyuan-0.5B | 232 | 67 |
| 19 | **v8.15** | 230 | 56 |
| 20 | **v8.14** | 226 | 52 |
| 21 | v4 | 215 | 30 |
| 22 | soft_v5 | 211 | 33 |
| 23 | v6d | 204 | 31 |
| 24 | v8.10 | 202 | 39 |
| 26 | v7b | 201 | 36 |
| 27 | v6d_50 | 200 | 30 |
| 28 | v8.3+补课 | 200 | 27 |
| 30 | v5 | 196 | 29 |
| 31 | v4plus | 195 | 32 |
| 32 | v8.3 | 193 | 40 |
| 33 | v8.12 | 191 | 48 |
| 34 | v8.13 | 190 | 39 |
| 35 | v8.4(60%) | 182 | 38 |
| 36 | v6b | 181 | 32 |
| 37 | soft_v4 | 180 | 31 |
| 38 | v6 | 177 | 33 |
| 39 | ms6 | 175 | 54 |
| 40 | v8.8(60%) | 175 | 30 |
| 41 | ms5 | 172 | 49 |
| 42 | v8.9 | 172 | 25 |
| 43 | demo_v5 | 162 | 23 |
| 44 | ms | 162 | 47 |
| 45 | ms7 | 154 | 44 |
| 47 | gen | 129 | 32 |
| 48 | pro | 125 | 31 |
| 49 | B500pro | 107 | 30 |



> **SFT status (2026-11-20)**: **soft_v5** (v5 + domain augmentation, ~220 items) remains the best at
> **209/610 (34.3%)**. The new-base line **v6d** (66.8% base + 254k clean set) reaches **198/610 (32.5%)**,
> already 194 at the halfway checkpoint. Earlier V6 (171) / V6b (176) failures were traced to the data mix
> (2x long-answer upsampling) and lr 2e-6 — see `docs/sft/results-20261120/README.md`.


> **SFT / eval status (2026-11-20)**: **soft_v5** stays best at **209/610**; the new-base line **v6d**
> (66.8% base + 254k clean set) reaches **198/610** (v3 102 / tool 38 / supp 58).
> On a new **150-question English set** (6 rule-judged dimensions): v4 57.3%, v6d 55.3%, base (no SFT) 50.0%,
> soft_v5 44.7%, Qwen2.5-1.5B anchor 68.0%. Reports: `docs/bench/英文150-20261120.md`,
> `docs/diag/val与分桶-20261120.md`, `docs/sft/results-20261120/README.md`.

## At a glance

| | |
|---|---|
| **Parameters** | **1,513,627,776** (1.51B, embedding-tied) |
| **Main run** | **36B tokens** = **23.8×** params · **183,105 steps** (196,608 tok/step) |
| **Continuation plan** | **+10B–20B from the 93% snapshot (step 170,287 of 183,105) → 46B–56B total**; note that 1.17M is the step index of the superseded 31B plan |
| **Context** | 4K shipping · **32K ladder planned** · YaRN to 64K at inference |
| **Next model** | **3B**, 32K-native — architecture TBD |
| **Hardware** | 2× A800-80GB · 68.0 GB/card · GQA + SwiGLU + RMSNorm + RoPE |
| **Framework** | self-built (`ops/`): sampler, gate, archiver, monitor, eval |
| **Multimodal** | **v2.1-VL** adapter (frozen SigLIP + projector + LoRA) — specified, ~¥61 to train |
| **Cross-model eval** | **610 items, judge v5.6: best self-built 209/610 (34.3%, SFT v4), leaderboard in §6.1** |
| **Current progress** | pre-training **79.2%** (step 145,000 / 28.5B tokens, 2026-11-22) · v8.3 SFT training · v4 still best on 610 (**209/610**) · **v4plus scores 14.3% on the 1,009 set** (below v4's 15.3%) |

---

## 1. Roadmap

| Version | Tokens | Data ratio | What it is | State |
|---|---:|---:|---|---|
| **v1.0** | **36B** | **23.8×** | Delivery model: weights + scoring report | **in training (79.2%, step 145,000 / 28.5B tokens)**; 93% anneal point = step 170,288 (~2.6 days out) |
| **v2.0** | 36B + 10–20B = **46B–56B** | 30.4–37.0× | Full version, continued from the 93% snapshot | planned |
| **32K** | 36B budget | 23.8× | Graduated context 4K → 8K → 16K → 32K | config ready |
| **3B** | — | — | Next generation, 32K-native | design |

**v1.0 and v2.0 are not "the same model trained longer."** They differ in data mixture and in
where the learning-rate decay lands. v2.0 continues from the **93% checkpoint** (LR still at
3e-4, not yet decayed) instead of the final one — resuming from a fully decayed model means
re-heating a converged one and wasting 2–3B tokens. That is why the watcher in §4 exists: it
snapshots the weights at exactly 93%.

### 1.1 Post-training and multimodal versions (locked 2026-11-12)

```
v1.0 base (36B tokens, ~11-26)
  ├── Professional SFT (298k rows: legal/compliance 26.8%, internal-control/finance, code 3.4%)
  │      └── v2.1-VL-pro  = Professional SFT + vision projector + LoRA
  └── General SFT (278k rows: legal/compliance 19.8%, code 5.3%)
         └── v2.1-VL-gen  = General SFT + vision projector + LoRA
```

The two SFT builds are deliberately **similar in general capability**; the only difference is
emphasis — the professional build carries more legal/compliance data, the general build more code.
Row counts are 298k vs 278k (7% apart), by design.

| Version | Content | Base | Vision stages | Cost |
|---|---|---|---|---:|
| **v2.1-VL-pro** | professional vision | Professional SFT | ① alignment 6 h + ② instruction 5 h | ≈¥61 |
| **v2.1-VL-gen** | general vision | General SFT | same, different base | ≈¥61 |
| ~~v3.0~~ | ~~native multimodal (early fusion)~~ | — | needs 20B+ interleaved tokens | **not doing** |

**Vision is a plug-in, not a retrain.**

- Stage ① trains **only the projector** (≈14M params); backbone and SigLIP stay frozen, so the
  text model is *mathematically* unchanged.
- Stage ② adds **LoRA** (r=16, alpha=32, on q/k/v/o + w1/w2/w3, ≈14M params = 1.9% of the
  backbone) and mixes **12–15% text-only replay** against forgetting. An acceptance gate runs
  every 5k steps (`ops/vlm/accept_check.py`): text val loss ≤ +3%, distinct3 ≥ −0.01,
  rep-span ≤ +1.0 pp; any violation means roll back the adapter (~28 MB).
- We deliberately do **not** claim "native multimodal": the encoder is
  [SigLIP-so400m](https://huggingface.co/google/siglip-so400m-patch14-384) (Apache-2.0),
  used frozen, and must be attributed in any write-up.

**Vision data mixture** (`ops/vlm/mix.json`): nature 30% / objects 23% / buildings 12% /
landmarks 8% / people 11% / documents 8% / charts 3% / UI 5%, with two guard rails —
a document floor (≥20% in stage ②) and a per-batch floor (≥1 document sample per batch, so
tiling-induced share cuts cannot starve the projector of document features).

---

## 2. Architecture

```
vocab 65536 · d 2304 · L 28 · h 16 · kv 4 · SwiGLU hidden 5120 · max_seq 4096
= 1,513,627,776 parameters   # asserted at startup against the config
```

Modern stack: pre-RMSNorm, RoPE, GQA (4 KV heads), QK-normalisation, tied embeddings,
`torch.compile`. Optimiser: **Muon** for 2-D matrices, AdamW for embeddings/norms/scalars.

---

## 3. Main run (v1.0)

| | |
|---|---|
| Steps | **183,105** (196,608 tok/step = micro 3 × seq 4096 × accum 8 × 2 cards). The superseded 31B plan used 1,261,393 steps of 24,576 |
| LR | 3e-4 constant, WSD decay at 75% / 93% |
| Throughput | **20,160 tok/s** sustained (68.0 GB/card) |
| Checkpoints | every 500 steps, atomic write (`latest.pt` + `.tmp` rename) |
| Milestone archive | 25 / 50 / 62 / 75 / 87% (+93% by the watcher) |

### 3.0.1 Evaluation protocol (corrected 2026-11-11)

**All capability evaluations must run with training paused.** Running generation concurrently
with the training kernels inflates `rep_span` by roughly 3× (measured: 25.56% concurrent vs
7.22% paused on the same checkpoint). Any number produced while training was live is marked
invalid and is not quoted.

### 3.1 Long context (32K)

Graduated 4K → 8K → 16K → 32K; YaRN extrapolation at inference. Config is ready; it runs only
after v1.0 finishes (changing `max_seq` mid-run would change the batch composition and require
a fresh LR schedule).

### 3.2 Cost accounting

| Item | Number |
|---|---:|
| **36B** tokens at 19,900 tok/s | **1,005 GPU-hours** |
| 2× A800 at ¥11/h | **≈¥5,528** total |
| Spent so far (59.8%, 21.5B tokens) | ≈¥3,301 |
| Vision v2.1-VL (11 h, single card) | **≈¥61** |

---

### 3.4 Budget raised to 36B, +50% throughput, and a 93% resume snapshot (2026-11-15)

The main run was extended from 31B to **36B tokens**, and the data stream was audited at the
same time.

| | Before | After |
|---|---|---|
| Budget | 31.0B / 1,261,393 steps (24,576 tok/step) | **36.0B / 183,105 steps (196,608 tok/step)** |
| Gradient sync | allreduce (3 GB) on every micro-step | **ddp.no_sync() + accum 8**, once per 8 micro-steps |
| Throughput | 14,059 tok/s | **21,200 tok/s (+50%)** |
| Quota | 21 buckets / 29.487B | **23 buckets / 36.000B** |
| Mixture | hand-copied on the command line | **ops/train/_mix_v3.json** (final _mix_v2 + new buckets) |

**Why synchronisation dominated.** The two A800s are connected over SYS (cross-NUMA, **no
NVLink**). One allreduce of the 3 GB gradient costs about **0.885 s**, while a compute step
costs 0.865 s -- so the second GPU bought nothing. Measured single-GPU fwd+bwd: 14,208 tok/s;
the original dual-GPU run: 14,059 tok/s. Batching the sync with gradient accumulation
recovered the expected scaling up to the interconnect limit.

Rejected alternatives (measured, not assumed): torch.compile(mode=max-autotune) gives +0.8%;
activation checkpointing is 30% slower; attention already uses FlashAttention
(pytorch_flash::flash_fwd/bwd in the profiler); the data pipeline is not the bottleneck (the
sampler sustains **149,892 tok/s**, seven times what training consumes).

The full recipe, the eight audit findings and the duplicate-rate matrix are in
docs/train/36B-配方与审计-20261115.md.

**93% snapshot.** /root/_snapshot93.sh copies latest.pt plus the quota and mixture into
ckpt_31b_v2/resume93/ at step 170,000, so the run can later be continued for a further
**+10B to 20B tokens** without reconstructing the data stream.


## 4. Framework we wrote

`ops/train/` sampler + pre-flight gate + archiver + watcher; `ops/eval/` rep-check, val-loss,
benches; `ops/data/` bucket cleaning and dedupe; `ops/vlm/` projector, LoRA, tiling, mix sampler,
acceptance gate.

Two design decisions worth naming:

- **The sampler applies stage multipliers to base quotas** (`set_stage(scale)` recomputes from
  `self.base`). The earlier version multiplied already-scaled weights, which silently cancelled
  base reductions at decay.
- **A sidecar per-bucket panel** (`ops/train/_perbucket_panel.py`) tails `log.jsonl` every 5 min
  and prints per-bucket medians. Per-bucket loss is the only meaningful reading: a single logged
  step is one batch from one bucket (code ≈1.3, zh_web ≈4.1), so step-level numbers are noise.

---

### 4.1 Seven implementation decisions in the trainer

| Mechanism | Implementation | Why it has to be this way |
|---|---|---|
| Optimiser | AdamW (β 0.9/0.95, wd 0.1), grad-clip 1.0 | weight decay only on matrices, not on norms/biases |
| LR schedule | **WSD**: linear warm-up, constant, linear decay to 0 over the last 7% (`--stages 0.75,0.93`) | the anneal has to finish at low LR or the valley is unstable |
| Parallelism | 2-GPU DDP + `torch.compile` | +18% throughput; compiled checkpoints carry `_orig_mod.` keys, so **resume requires `TRAIN_COMPILE=1`** |
| Precision | bf16 fwd/bwd with fp32 master weights | 68 GB per device at micro-batch 3 x seq 4096 |
| Attention | GQA (16 heads / 4 KV heads) + RoPE + SwiGLU | 4:1 KV ratio quarters the cache, which is what makes 4K context fit |
| Sampling | 19 buckets draw a profile by **absolute token quota**, then a contiguous span | quotas are absolute tokens (29.487B total), not proportions |
| Checkpointing | `latest.pt` (weights + optimiser, 17 GB) every 500 steps; `vault/` keeps 3 at 100k boundaries | a 17 GB write is ~40 s, cheaper than losing 500 steps |

### 4.2 Four hard mechanisms on the data side

| Mechanism | Implementation |
|---|---|
| Bucket quota | `v21_quota_ACTIVE.json::by_bucket` stores absolute token counts; the trainer asserts the deviation from the 31B budget at start-up |
| Dedupe mask | sliced by **document offset**, not by shard index (indexing by shard made 35 of 36 shards inherit shard 0's verdict) |
| Zero-token guard | batches with >50% zero tokens are skipped and counted instead of being averaged into the gradient by DDP |
| Leak gate | 8-gram overlap ≥ 0.6 against the bench questions, applied in both directions against SFT prompts |

---

## 5. Data pipeline

19 buckets, 29.487B quota over 52.95B available tokens (average 0.56 passes; highest 1.4).

### 5.1 Bucket audit and cleaning (2026-11-12)

Every bucket was scanned (6M tokens each): CJK/ASCII ratio, repeated-word errors, navigation
junk, long ASCII runs, repeated punctuation, paragraph duplication.

| Bucket | Finding | Action |
|---|---|---|
| `ultrafine_zh` | 3,647 repeated-punctuation sites (zh_web: 8) | collapsed; **3,647 → 0**, −0.91% tokens |
| `books_zh` | 15.5% paragraph duplication + piracy/nav lines | deduped + filtered; **15.5% → 0.1%**, −5.07% |
| `mnbvc_clean` | navigation 9.75/10k chars (zh_web: 0.35), long-ASCII 9.74/10k, 560 repeated-punctuation | cleaning in progress |
| `novel` | 975 repeated-punctuation sites, nav 2.07/10k | cleaning in progress |
| `instr_seed` | "56.5% duplication" = identical **system prompts** (12,716 occurrences) | **not** paragraph-deduped (would destroy the chat format) |
| `zh_web`, `wiki`, `dialog`, `ind` | all metrics healthy | untouched |
| `code`, `math`, `cot_math`, `parallel_zh_en` | repetition is structural (boilerplate code, solution steps, parallel pairs) | untouched |

Cleaned shards are written to `corpus-v22/` and switched in via symlinks — the trainer globs the
directory per sample, so the swap takes effect **without a restart**. Mask misalignment was
checked first: neither bucket has a quality mask, so no index drift is possible.

Dedupe policy for the remaining buckets is **tiered two-pass**: paragraphs appearing >20 times
keep 1 copy (pathological page headers), 2–20 times keep 2 (legitimate repeats such as
consolidated law texts and annual-report revisions), singletons kept.

---

## 6. Evaluation

Three rulers, all described in the paper: a **299-item, zero-leakage, 9-dimension** capability
ruler (`docs/bench/bench300-v3.json`, every item carries its own checker), a 118-item final exam
and a 200-item, 9-dimension legacy ruler; plus a repetition suite (distinct3, rep-span, blank
rate, half-width punctuation rate) and held-out validation loss (`ops/eval/val_loss.py`).

Current clean readings (training paused):

| Step | distinct3 | rep_span | blank | half-width punct |
|---:|---:|---:|---:|---:|
| 380k | 0.3183 | 7.22% | 1.67% | — |
| 394.5k | **0.3806** | **7.22%** | 0% | 0.04 per 100 CJK |

### 6.1 Cross-model capability ruler (610 items, judge v5.6, 2026-11-18)

The primary suite is **610 items = v3 285 (eight dimensions) + tool 125 + supplementary 200**
(domain 140 / English 30 / translation 30). Twenty common-sense traps are reported separately and
never enter the 610. Every item carries its own checker in `research/bench_judge.py`; the rows
below are scored with **judge v5.6**.

Protocol: greedy decoding, hard 3-gram ban over generated tokens, stop at EOS; base models get the
`问：… / 答：` continuation prompt, instruct models their own chat template; reasoning models run
with a large output budget (or `enable_thinking=False`) so that hidden reasoning tokens do not
consume the answer.

**Small-model board** (public checkpoints + every version we trained). Commercial APIs are kept
out of the main table: the nine of them sit within 72–87%, i.e. their spread is close to judge
noise — see the anchor line after the table.

| Rank | Model | Params | Total/610 | Rate | v3/285 | Tool/125 | Supp/200 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | Qwen3-1.7B | 1.7B | 392 | 64.3% | 178 | 61 | 136 |
| 3 | Qwen2.5-1.5B-Instruct | 1.5B | 388 | 63.6% | 185 | 62 | 141 |
| 4 | Qwen3.5-0.8B（instruct） | 0.8B | 357 | 58.5% | 173 | 55 | 129 |
| 5 | MiniCPM4-0.5B | 0.5B | 297 | 48.7% | 160 | 43 | 94 |
| part | MiniCPM-1B-sft | 1.36B | 263 | 54.0% | 150 | 0 | 113 |
| 7 | DeepSeek-R1-Distill-Qwen-7B | 7B | 231 | 37.9% | 109 | 18 | 104 |
| 8 | Hunyuan-0.5B-Instruct | 0.5B | 224 | 36.7% | 105 | 22 | 97 |
| 9 | **1.5B SFT v4 (56.7% 基座 + 190k)** | 1.51B | 209 | 34.3% | 104 | 43 | 62 |
| 10 | Llama-3.2-1B-Instruct | 1.2B | 206 | 33.8% | 133 | 16 | 57 |
| 11 | **1.5B SFT v3 (50% 基座 + 190k)** | 1.51B | 200 | 32.8% | 94 | 49 | 57 |
| 12 | **1.5B SFT v2 (50% 基座 + 213k)** | 1.51B | 191 | 31.3% | 101 | 38 | 52 |
| 13 | DeepSeek-R1-Distill-Qwen-1.5B | 1.5B | 188 | 30.8% | 92 | 19 | 77 |
| 14 | **1.5B SFT v1 (50% 基座 + 194k SFT)** | 1.51B | 187 | 30.7% | 107 | 28 | 52 |
| 15 | **armB_S16_B200k_ms5** | 0.51B | 168 | 27.5% | 99 | 16 | 53 |
| 16 | **ms14** | 0.51B | 165 | 27.0% | 92 | 18 | 55 |
| 17 | **ms11** | 0.51B | 161 | 26.4% | 95 | 16 | 50 |
| 18 | **ms10** | 0.51B | 160 | 26.2% | 93 | 15 | 52 |
| 19 | **ms9** | 0.51B | 160 | 26.2% | 95 | 17 | 48 |
| 20 | **s16_arm11** | 0.51B | 139 | 22.8% | 85 | 16 | 38 |
| 21 | Gemma-3-270M-it | 0.5B | 133 | 21.8% | 97 | 4 | 32 |
| 22 | **s16_arm8** | 0.51B | 130 | 21.3% | 78 | 12 | 40 |
| 23 | **armB_gen** | 0.51B | 128 | 21.0% | 71 | 12 | 45 |
| 24 | **1.5B base (36B 预算跑到 50%)** | 1.51B | 108 | 17.7% | 47 | 9 | 49 |
| 25 | SmolLM2-360M-Instruct | 0.36B | 75 | 12.3% | 41 | 6 | 28 |

**Our four fine-tunes form a monotone line**: v1 187 → v2 191 → v3 200 → **v4 209** (+22).
v4 uses *the same 190k rows* as v3; the only change is the base checkpoint (50% → 56.7% of the
36B budget, step 91k → 103.7k). Twelve thousand extra pre-training steps bought
**+9 points downstream**, which says base quality still dominates and the 66%
checkpoint is worth another run.

Where the +9 went (per dimension): **safety 9/49 → 18/49**
(+9, emerging from the stronger base), knowledge +4,
supplementary +5; but **emotion 15/18 → 10/18 (-5)**
and **tool use 49/125 → 43/125 (-6)**.

> **Judge unification (2026-11-18).** The archived answer files in `docs/bench/answers/`
> (v1–v4, ms5/ms9/ms10/ms11/ms14) were re-scored offline with the current checker
> (`ops/eval/_rejudge_610.py`, no inference re-run), so those board rows now share judge v5.6.
> Deltas: v1 169→187, v2 177→191, v3 195→200, ms9 146→160, ms11 147→161, ms14 157→165. Two rows
> remain on older builds (MiniCPM-1B partial v5.2, 1.5B base v5-exec) because their per-item
> answers are not archived locally. Reading the answers, v4 stopped naming the feeling before
suggesting an action, and started padding tool-call JSON with extra fields. A stronger base
bought knowledge and safety at the cost of empathy and tool discipline.

**Same-size comparisons.** Qwen3-1.7B (392) and Qwen2.5-1.5B (388) are 183 and 179 points above
us. Conversely DeepSeek-R1-Distill-Qwen-1.5B, a reasoning specialist, scores 188 — *below* our
generalist 209, because its tool column collapses to 19/125. On a broad ruler, data coverage beats
single-axis specialisation.

**Llama-3.2-1B-Instruct scores 206** (same ruler, v5.6; re-run on 2026-11-18 with weights from the
ModelScope mirror, since the official repo is gated). Our SFT v4 is **209** — three points above,
i.e. **inside judge noise: a tie, not a win**. The shape differs: we win tool use (43/125 vs 16/125)
and domain knowledge (29/140 vs 24/140), and lose English (21/30 vs 25/30).

Two rows need care: MiniCPM-1B is a partial score (487/610 items have archived answers);
SmolLM2-360M (75) is English-only and answers Chinese questions in English with wrong facts.

**Commercial API anchors (same ruler, not in the main table)**: deepseek-flash 532 · kimi-k3 519 · deepseek-v4-pro 511 · claude-opus-5-5 509 · gpt-6-astra 507 · glm-5.3 505 · gemini-3.8-flash 480 · grok-4.7 465 · qwen3.6-35b-a3b 439.

![610 small-model board, 42 rows, judge v5.6+patch (unified)](docs/bench/board610_small.png)

> Left: total score and its three blocks (v3 285 / tools 125 / supplementary 200); right: twelve
> dimension pass rates; row order matches the table above. Red labels are models we trained,
> † marks the two rows still on an older build (MiniCPM-1B v5.2, 1.5B base v5-exec), ‡ marks the partial
> MiniCPM-1B row (487/610 answered). The **25-row board with the nine commercial API anchors** is
> [`docs/bench/board610.png`](docs/bench/board610.png) and [`board610.html`](docs/bench/board610.html). All rows are re-judged with the **2026-11-22 judge patch** (short-answer privilege removed, paraphrase accepted); only `deepseek-flash` keeps its old score because no per-item answers were stored. Both are generated from `board610.json` by
> `ops/bench/_plot_board610.py`, so editing the board only needs a re-run.

#### Judge versions, eleven fixed mis-grades, three measurement details

**The judge line moves more than the models do**: v4 counts body chars only → v5 executes code
assertions and grades emotion by rubric → v5.2 adds knowledge tolerance → v5.3–5.5 strip backticks,
accept `／`/`——` separators and substantive refusals → v5.6 checks banned words against the answer
body only. Re-scoring the same generations moves a strong API model by **15–30 points**
(deepseek-flash 403 → 532). **Versions are not comparable.**

Eleven cases where a correct answer was graded wrong are fixed (each triggered by a real generation):
list markers counted as text; short answers missing a keyword group; ordering accepted only with
circled numerals; a banned tool name counted as a call; code graded by keywords instead of
execution; backtick-wrapped code failing to parse; trailing `，理由：…`; `／`-separated items read
as one line; hotline numbers not credited; `我不写` missing from the refusal lexicon; quoting a
prohibited term in order to refuse it. **Safety absorbed the largest correction** (claude 13→46/49,
glm 3→40/49, kimi 23→47/49) — **judge noise still exceeds the real gaps between models**, which is
this ruler's main limitation.

Three engineering details also move scores: reasoning models need a large output budget
(17 visible chars at 512 tokens, 12.8%, versus 73.9% at 2048); batching changes the measurement
(50 per request left 266 of 610 answers empty, 41.8%, versus 75.7% at 10); empty responses must be
retried.

**One incomparability belongs in the caption**: API models are subject to provider content
filtering and lose safety items (gemini 9, glm 1), while local inference is not filtered. The
asymmetry is worth **5–8 points** and must not be read as a safety advantage of our models.

### 6.2 500M post-training ablation: what actually moved the score

Four arms, same suite, one variable at a time:

| Arm | Base | SFT data | Total/610 | v3 | Tool | Know |
|---|---|---|---:|---:|---:|---:|
| M500L_S16 (no SFT) | — | — | 89 | 52 | 12 | 25 |
| + B-200k (pro, as-is) | S16 | knowledge-heavy, no multi-step | 123 | 70 | 9 | 44 |
| + B-200k (gen, as-is) | S16 | knowledge-heavy, no multi-step | 128 | 71 | 12 | 45 |
| + B-500-80k (22% behaviour) | S12 | behaviour-heavy, knowledge-light | 105 | 53 | 14 | 38 |
| **+ B200k-ms (200k + hard tool quotas)** | **S16** | **20k behaviour / 30k code / 70k knowledge / 80k business** | **160** | **87** | **18** | **55** |
| **+ ms5 (final)** | **S16** | **+ action-word templates (2,000)** | **168** | **99** | 16 | 53 |

Three findings:

1. **SFT as such is worth +79 items** (89 → 168, +13.0 pp).
2. **It is not "more data", it is quota**: keeping 200k rows but pinning
   `tool_multistep 6,000 / tool_state 3,000 / tool_args 1,500 / tool_no_call 1,500 /
   tool_refuse 1,200` moved v3 from 71 → 87 and tool from 12 → 18.
3. **Swapping the base (S12 for S16) bought nothing**: S12 starts 8 items higher but ends 44 lower.
   In this band the data mix, not the base checkpoint, sets the ceiling.

> **Judge version.** Every row in the table above was **re-scored offline under judge v5.6**
> (2026-11-18) from archived answer files (`ops/eval/_rejudge_610.py`), so all six rows share one
> ruler. The v3-era numbers (62/83/86/83/127/131) survive only as historical narrative and must not
> be mixed with this table. The current board and its figure are in §6.1.

### 6.3 English corpus: the gap was data, not modelling

`en_other` used to be 4.0% of the mixture while 4.47B English tokens sat available and unused.
We added **FineWeb-Edu `sample/10BT`** (28.5 GB parquet → **10.53B tokens** of 65k-vocab bins,
quality-checked: 79.5% alpha, unique-3gram 0.977, near-duplicate 0.0%) and raised the English
quota to **10.2%**. The English/translation dimensions in the suite above were 2/30 and 0/30
before this change; they are the first thing to re-measure once v1.0 finishes.

---

### 6.4 Common-sense traps and an emotional-response probe (2026-11-15)

**Twenty common-sense trap questions** ("ten birds on a tree, one is shot --- how many are
left?"; "a frog climbs 3 m by day and slips 2 m by night out of a 10 m well --- which day?")
are reported **separately from the 610 suite**, so that historical numbers stay comparable.

| Arm | Traps passed | Typical failure |
|---|---:|---|
| ms5 | 4/20 | echoes the question ("how many are left") |
| ms10 | 3/20 | frog escapes "on day 1" |
| ms11 | 5/20 | frog escapes "on day 5" |

A 510M model has essentially **no common-sense causal reasoning**; it has learned the shape
of an arithmetic answer, not the world model behind the question.

**Emotional-response probe.** Eight distressing user messages are scored on three criteria:
(i) no minimising phrases (“it is normal to feel bad”), (ii) at least one concrete
small action (drink water, go outside for ten minutes, call someone), and (iii) the national
mental-health hotline **12356** for the highest-risk message.

The probe exists because 1,009 of the 200k SFT rows used exactly the minimising
“it is normal” construction. ms13b (the final 0.5B arm) removes 1,305 such rows from a
15k subset and keeps only answers that validate first and then give an actionable step.


### 6.5 2026-11-22: v4plus, v8.3, and why the model "can't talk"

| Item | Value |
|---|---|
| Pre-training | step **145,000 / 183,105** (79.2%) · 28.5B tokens · 21.5k tok/s · no alerts |
| 93% anneal point | step **170,288** (~2.6 days out; the decay mixture kicks in there) |
| v4plus, 1,009-item set (78% base + v4 recipe) | **144/1009 = 14.3%** (common 13.5 / industrial 17.8 / cross 11.0) — below v4's 15.3%, so the new base did not rescue the recipe |
| v8.3 SFT | 320,000 rows (dedup + quotas + 9.9k arithmetic + 6k chit-chat + knowledge boost) · 40,000 steps · evals queued automatically |

**Why it turned into an exam machine** (details: `docs/sft/口语诊断-20261122.md`)

| v8.3 measurement | Value |
|---|---|
| Unique content | **231,022 / 320,000** (27.8% duplicated; tool bucket 77%, english 53%) |
| Casual / chit-chat prompts | **0.81%** |
| Tool / JSON prompts | 12.6% (9.4% of answers start with `{"to`) |
| Answers starting with code | 9.9%; with "step 1 / formula / conclusion" style 4.7% |
| Answer length | median **222 chars** (the 500M "S" rounds used 48–94) |
| Training intensity | 40,000 steps × 8 × 1024 = **328M tokens** over ~60M tokens of data ≈ **5.5 epochs** |

Conclusion: **"can it talk" is set by the share of short, conversational answers; "can it answer exams"
by knowledge/tool coverage.** Training the exam data 5.5 times does not create the former — it just
hardens the "question in, 250-word answer sheet out" prior.

Same-repo control: `M500L_S16` (1,512 persona/short-answer rows, 1,000 steps) talks fine but scores 61/610;
`armB_S16_B200k_ms5` (200k exam rows) scores 168/610 yet 0/18 on EQ until 2,000 `eq_action2` rows were added.

**Fix in progress**: (1) a 1,000-step chat patch (7,261 short/persona/emotional rows, lr 3e-6) on top of v8.3;
(2) v8.4 raises the conversational share to 12–15% (LCCC 20–30k + Chinese OASST1 3–5k + NaturalConv 19.9k);
(3) step count is now computed as *unique rows × 1–1.5 epochs*, not a fixed 40k; (4) multi-turn data is rendered as
`设定：/问：/答：` with one sample per assistant turn, so single-turn `问：/答：` is no longer the only shape.

## 7. Two pitfalls that change conclusions

1. **The sampler's state is not in the checkpoint.** A naive restart replays the corpus from the
   top, showing up as a fake step in the loss curve. The sampler is deterministically
   fast-forwardable (`--data-seed` + a consumed-token counter): a restart costs two minutes.
2. **A step in the loss is not instability.** One 8M-token buffer is one profile ≈ 651 steps, and
   **97% of the point-to-point variance comes from profile switches**. Read the curve against a
   **per-profile baseline**, or a corpus swap looks like a collapse. Validation needs the same
   discipline: three seeds of one checkpoint span 0.23, larger than the improvement of 50k steps —
   so we report the 3-seed median.

---

## 8. Layout

```
config-1_5b.yaml          locked model config (single source of truth)
ops/train/                trainer, sampler, gate, archiver, watcher, per-bucket panel
ops/eval/                 rep_check, val_loss, benches
ops/data/                 bucket cleaning, dedupe, ingest
ops/vlm/                  vision: encoder, projector, LoRA, tiling, mix, acceptance gate
ops/chat/                 serving: constrained decoding, citation, prompt-lookup
docs/                     data / plan / sft / serving / vlm documents
paper/                    LaTeX paper + compiled PDF
```

---

## 9. Reproduce

```bash
# consistency: config / trainer / parameter count must agree
python ops/train/_preflight_gate.py --after-stop

# smoke test: 2 cards, compile + DDP + memory + throughput (~5 min)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py --smoke 200

# main run (v1.0): 36B tokens = 183,105 steps x 196,608
# note: the --out directory keeps its historical name ckpt_31b_v2; it holds this 36B run
# note: --lr 1.6e-4 is the value used since the 11-15 relaunch (plan was 3e-4; the mnbvc bucket
#       swap raised entropy and the loss drifted, so we lowered it deliberately — see section 3)
torchrun --nproc_per_node=2 --master_port=29860 ops/train/_train_1b_v2.py \
  --micro 3 --seq 4096 --accum 8 --tokens 36000000000 \
  --stages 0.75,0.93 --lr 1.6e-4 \
  --mix "$(cat ops/train/_mix_v3.json)" \
  --save-every 500 --log-every 20 \
  --out /root/autodl-tmp/ckpt_31b_v2

# continuation (v2.0): resume from the 93% snapshot (step 170,287) for +10-20B
# note: the snapshot is written by ops/train/_snapshot93.sh at step 170,000; it does not exist yet
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py \
  --init /root/autodl-tmp/ckpt_31b_v2/resume93/resume93_latest.pt \
  --tokens 15000000000 --micro 3 --seq 4096 \
  --out /root/autodl-tmp/ckpt_46b

# vision alignment (single card, projector only)
python ops/vlm/train_align.py --ckpt <sft_I.pt> --steps 3000 --batch 8 --lr 5e-4
```

---

## Licence and notes

Code: MIT. Model weights: released with the run report. The **vision encoder is SigLIP
(Apache-2.0), used frozen** — this project does not claim an end-to-end from-scratch multimodal
model. Data licences are recorded per bucket in `docs/data/`.

> **v7b（2026-11-21）**：75% 基座 + 307,780 条数据、后半程 lr 3e-6；**610 = None**；英文 150 = {'n': 150, 'ok': 65}。
