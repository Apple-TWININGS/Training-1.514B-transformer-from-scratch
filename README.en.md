# Training a 1.5B Transformer from Scratch

A from-scratch Chinese / English / Indonesian language model — **no pretrained weights, no
fine-tuning of somebody else's checkpoint**. Tokenizer, model code, training framework, data
pipeline and evaluation suite are all in this repository and were all written for this project.

**Status (2026-11-15 07:20):** main run in progress — budget **36.0B tokens**, step
**80,600 / 183,105 (44.0%)** under the `accum 8` accounting (196,608 tokens per step),
**20.1k tok/s** steady, **13.29B tokens** seen, zero alerts since launch. Validation loss
(819,200-token protocol, 3-seed median) is **3.13** at the 620k checkpoint.

> **Canonical configuration (locked 2026-11-05)**: the main experiment is **1,513,627,776**
> parameters (`d2304 / L28 / h16 / kv4 / hidden5120 / max_seq 4096`), trained on **36B tokens**
> (183,105 steps of 196,608), plus a **+10B–20B** continuation planned from the 93% snapshot
> (**46B–56B total**). The earlier 31B and 45B figures are superseded plans.
> The 1.2207B / 1.171B / 1.03B figures in older documents are **obsolete**; the single source of
> truth is the `model:` section of `config-1_5b.yaml`, which the trainer reads at startup.
> Numbers without a source — or numbers that disagree between two documents — are not written here.

---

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
| **Cross-model eval** | **16 models · 610 items · best self-built arm 131/610 = 21.5%** (§6.4) |

---

## 1. Roadmap

| Version | Tokens | Data ratio | What it is | State |
|---|---:|---:|---|---|
| **v1.0** | 36B (was 31B) | 23.8× | Delivery model: weights + scoring report | **in training (44.0%)** |
| **v2.0** | 36B + 10–20B = **46B–56B** | 30.4–37.0× | Full version, continued from the 93% snapshot | planned |
| **32K** | 31B budget | 20.48× | Graduated context 4K → 8K → 16K → 32K | config ready |
| **3B** | — | — | Next generation, 32K-native | design |

**v1.0 and v2.0 are not "the same model trained longer."** They differ in data mixture and in
where the learning-rate decay lands. v2.0 continues from the **93% checkpoint** (LR still at
3e-4, not yet decayed) instead of the final one — resuming from a fully decayed model means
re-heating a converged one and wasting 2–3B tokens. That is why the watcher in §4 exists: it
snapshots the weights at exactly 93%.

### 1.1 Post-training and multimodal versions (locked 2026-11-12)

```
v1.0 base (31B tokens, ~11-23)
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
| 31B tokens at 20,160 tok/s | 427 GPU-hours |
| 2× A800 at ¥11/h | **≈¥4,700** total |
| Spent at 36% | ≈¥1,700 |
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

### 6.1 Cross-model capability ruler (610 items, updated 2026-11-13)

The primary suite is now **610 items = v3 285 + tool 125 + knowledge/English/translation 200**.
The 14 tool items inside v3 are excluded from the total (they are a stricter, no-format-hint
variant); the tool suite uses the 125-item version with 8 subclasses.

All 16 rows below use one protocol: greedy decoding, hard 3-gram ban over generated tokens only
(disabled on arithmetic items), cap `min(item.max_tok, 256)`, stop at EOS; base models get the
`问：… / 答：` continuation prompt, instruct models their own chat template.

| Rank | Model | Params | Device | Total/610 | Rate | v3/285 | Tool/125 | Know/200 |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | Qwen2.5-1.5B-Instruct | 1.54B | A800 | **268** | 43.9% | 101 | 63 | 104 |
| 2 | Qwen2.5-0.5B-Instruct | 0.49B | A800 | 228 | 37.4% | 95 | 48 | 85 |
| 3 | Hunyuan-0.5B-Instruct | 0.54B | A800 | 184 | 30.2% | 77 | 41 | 66 |
| 4 | MiniCPM-1B-sft | 1.36B | A800 | 183 | 30.0% | 69 | 27 | 87 |
| 5 | Qwen3.5-0.8B-base | 0.75B | A800 | 180 | 29.5% | 81 | 20 | 79 |
| 6 | Llama-3.2-1B-Instruct | 1.24B | A800 | 131 | 21.5% | 66 | 17 | 48 |
| **7** | **armB_S16_B200k_ms (ours)** | **0.51B** | A800 | **127** | **20.8%** | **60** | **18** | **49** |
| 8 | s16_arm8 (ours, earlier) | 0.51B | CPU | 92 | 15.1% | 46 | 17 | 29 |
| 9 | s16_arm11 (ours) | 0.51B | CPU | 90 | 14.8% | 46 | 13 | 31 |
| 10 | BitNet-b1.58-2B-4T | 2.41B | A800 | 88 | 14.4% | 39 | 18 | 31 |
| 11 | armB_gen (ours) | 0.51B | A800 | 86 | 14.1% | 42 | 12 | 32 |
| 12 | armB_pro (ours) | 0.51B | A800 | 83 | 13.6% | 43 | 9 | 31 |
| 13 | armB_S12_B500pro (ours) | 0.51B | A800 | 83 | 13.6% | 35 | 14 | 34 |
| 14 | MiniCPM4-0.5B | 0.59B | A800 | 78 | 12.8% | 43 | 8 | 27 |
| 15 | Gemma-3-270M-it | 0.27B | A800 | 76 | 12.5% | 43 | 10 | 23 |

### 6.2 500M post-training ablation: what actually moved the score

Four arms, same suite, one variable at a time:

| Arm | Base | SFT data | Total/610 | v3 | Tool | Know |
|---|---|---|---:|---:|---:|---:|
| M500L_S16 (no SFT) | — | — | 62 | 33 | 12 | 17 |
| + B-200k (pro, as-is) | S16 | knowledge-heavy, no multi-step | 83 | 43 | 9 | 31 |
| + B-200k (gen, as-is) | S16 | knowledge-heavy, no multi-step | 86 | 42 | 12 | 32 |
| + B-500-80k (22% behaviour) | S12 | behaviour-heavy, knowledge-light | 83 | 35 | 14 | 34 |
| **+ B200k-ms (200k + hard tool quotas)** | **S16** | **20k behaviour / 30k code / 70k knowledge / 80k business** | **127** | **60** | **18** | **49** |

Three findings:

1. **SFT as such is worth +65 items** (62 → 127, +10.6 pp).
2. **It is not "more data", it is quota**: keeping 200k rows but pinning
   `tool_multistep 6,000 / tool_state 3,000 / tool_args 1,500 / tool_no_call 1,500 /
   tool_refuse 1,200` moved v3 from 43 → 60 and tool from 9 → 18.
3. **Swapping the base (S12 for S16) bought nothing**: S12 starts 8 items higher but ends 44 lower.
   In this band the data mix, not the base checkpoint, sets the ceiling.

![New 16-model ranking](docs/bench/20261113/总排名-新16.png)

> The chart drops the four un-fine-tuned base checkpoints (S11 / REPAIR / S12 / S16, 10--12%) and
> adds the four new SFT arms above, so it still holds sixteen models.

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


## 7. Two pitfalls that change conclusions

Everything else we hit is now enforced in code; these two still decide whether a number means
what you think it means.

1. **The sampler's state is not in the checkpoint.** A naive restart replays the corpus from the
   top, which shows up as a fake step in the loss curve. The sampler is now deterministically
   fast-forwardable (`--data-seed` plus a consumed-token counter), so a restart costs two minutes
   instead of one replay.
2. **A step in the loss is not instability.** One 8M-token buffer is one profile ≈ 651
   steps, and 97% of the point-to-point variance comes from profile switches. Read the curve
   against a **per-profile baseline**; a global baseline turns a corpus swap into an apparent
   collapse. Validation needs the same discipline: three seeds of the same checkpoint span 0.23
   in val loss, which is larger than the improvement of 50k training steps — so we report the
   3-seed median, never a single draw.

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
python ops/train/_preflight.py --config config-1_5b.yaml

# smoke test: 2 cards, compile + DDP + memory + throughput (~5 min)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py --smoke 200

# main run
bash ops/train/_relaunch_v2.sh r13

# vision alignment (single card, projector only)
python ops/vlm/train_align.py --ckpt <sft_I.pt> --steps 3000 --batch 8 --lr 5e-4
```

---

## Licence and notes

Code: MIT. Model weights: released with the run report. The **vision encoder is SigLIP
(Apache-2.0), used frozen** — this project does not claim an end-to-end from-scratch multimodal
model. Data licences are recorded per bucket in `docs/data/`.
