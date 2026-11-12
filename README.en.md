# Training a 1.5B Transformer from Scratch

A from-scratch Chinese / English / Indonesian language model — **no pretrained weights, no
fine-tuning of somebody else's checkpoint**. Tokenizer, model code, training framework, data
pipeline and evaluation suite are all in this repository and were all written for this project.

**Status (2026-11-12):** main run in progress — step **454,350 / 1,261,393 (36.0%)**,
**20,160 tok/s** steady, **11.17B tokens** seen, zero alerts since launch.

> **Canonical configuration (locked 2026-11-05)**: the main experiment is **1,513,627,776**
> parameters (`d2304 / L28 / h16 / kv4 / hidden5120 / max_seq 4096`), trained on **31B tokens**
> for the v1.0 delivery, plus a self-funded **15B** continuation (**46B total**).
> The 1.2207B / 1.171B / 1.03B figures in older documents are **obsolete**; the single source of
> truth is the `model:` section of `config-1_5b.yaml`, which the trainer reads at startup.
> Numbers without a source — or numbers that disagree between two documents — are not written here.

---

## At a glance

| | |
|---|---|
| **Parameters** | **1,513,627,776** (1.51B, embedding-tied) |
| **Main run (v1.0)** | **31B tokens** = **20.48×** params · 1,261,393 steps |
| **Follow-up (v2.0)** | **+15B from the 93% checkpoint → 46B total (30.4×)** |
| **Context** | 4K shipping · **32K ladder planned** · YaRN to 64K at inference |
| **Next model** | **3B**, 32K-native — architecture TBD |
| **Hardware** | 2× A800-80GB · 68.0 GB/card · GQA + SwiGLU + RMSNorm + RoPE |
| **Framework** | self-built (`ops/`): sampler, gate, archiver, monitor, eval |
| **Multimodal** | **v2.1-VL** adapter (frozen SigLIP + projector + LoRA) — specified, ~¥61 to train |

---

## 1. Roadmap

| Version | Tokens | Data ratio | What it is | State |
|---|---:|---:|---|---|
| **v1.0** | 31B | 20.48× | Delivery model: weights + scoring report | **in training (36.0%)** |
| **v2.0** | 31B + 15B = **46B** | 30.4× | Full version, continued from the 93% checkpoint | planned |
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
  ├── v1.5-I  SFT industrial (641k rows: contracts / policies / government docs)
  │      └── v2.1-VL    = v1.5-I + vision projector + LoRA    ← primary vision release
  └── v1.5-C  SFT code (392k rows)
         └── v2.1-VL-C  = v1.5-C + vision projector + LoRA    ← code/UI vision release
```

| Version | Content | Base | Vision stages | Cost |
|---|---|---|---|---:|
| **v2.1-VL** | industrial vision | `v1.5-I` | ① alignment 6 h + ② instruction 5 h | ≈¥61 |
| **v2.1-VL-C** | code vision | `v1.5-C` | same, different base | ≈¥61 |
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
| Steps | 1,261,393 (24,576 tok/step = 3 micro × 4096 × 2 cards) |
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

Two rulers, both described in the paper: a 118-item final exam and a 200-item,
9-dimension capability ruler; plus a repetition suite (distinct3, rep-span, blank rate,
half-width punctuation rate) and held-out validation loss (`ops/eval/val_loss.py`).

Current clean readings (training paused):

| Step | distinct3 | rep_span | blank | half-width punct |
|---:|---:|---:|---:|---:|
| 380k | 0.3183 | 7.22% | 1.67% | — |
| 394.5k | **0.3806** | **7.22%** | 0% | 0.04 per 100 CJK |

---

## 7. Five pitfalls worth writing down

1. **Stage multipliers must apply to base quotas**, not to already-scaled weights.
2. **Concurrent evaluation invalidates generation metrics** (3× rep-span inflation).
3. **A projector must be scale-matched**: raw MLP output had row norm ≈4,039 against token
   embeddings ≈2.2 (1,800×), and the model treated images as numeric noise.
4. **Labels must be shifted one position**: 1:1 alignment teaches the model to copy its input;
   loss fell to 0.08 while generation collapsed into `::::`.
5. **Truncation-draft speculative decoding does not pay off at 1.5B**: acceptance stayed at
   4–10% across 4/8/14/20-layer drafts and every configuration was *slower* than plain greedy.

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
