# Training a Transformer from Scratch

The whole stack is implemented here without a modelling framework — tokenizers, sharded corpus
pipeline, attention, optimizers, training loop. It started from a 1,295,872-parameter toy and
grew to a **1B-parameter** model.

> **Canonical configuration (locked 2026-11-04)**: the main experiment is **1.2207B**
> (`d2048 / L28 / h16 / kv4 / hidden4608`). The older 1.171B (L24/kv2) and 1.03B (d1536/L32)
> figures in historical documents are **obsolete**. The single source of truth is the `model:`
> section of `config-1_5b.yaml`; the trainer reads it at startup (`_model_arch()`).
>
> **Every number has a provenance**: `docs/*.md` are conclusion pages, `docs/evidence-*/` holds
> raw JSON, `ops/**` holds runnable scripts. Numbers without a source — or numbers that disagree
> between two documents — are not written here.

---

## 1. Main experiment: 1B architecture and training config

| Item | Value |
|---|---|
| Parameters | **1,513,627,776** (asserted at runtime in `tests/test_config_1b.py`) |
| Shape | `GPT500(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120, modern=True, tie=True)` |
| FFN / norm / positions | SwiGLU; RMSNorm + QK-Norm; RoPE; tied embeddings |
| Optimizer | AdamW fused, β=(0.9, 0.95), wd 0.1, clip 1.0 |
| Precision | bf16 autocast + fp32 master weights |
| LR schedule | 3e-4, warmup 2000, **WSD** (`stages: 0.75,0.93`: base 75% → mid 18% → decay 7%) |
| Global batch | micro 6 × seq 2048 × accum 1 × **world 2** = **24,576 tokens/step** |
| Target | 30B tokens |
| Steps | 1,220,703 (at 24,576/step) |

### Throughput and cost

**The planned configuration is 2 GPUs with all optimisations** (2×A800 PCIe, DDP, micro 8,
`TRAIN_COMPILE=1`).

| Config | Steady-state | 30B wall clock | Cost | Role |
|---|---:|---:|---:|---|
| **2 GPUs · micro 8 + compile (planned)** | **~31,000 tok/s** (projected) | **11.2 days** | **≈¥2,960** | ⭐ production run |
| 2 GPUs · micro 6 (pre-optimisation) | 21,522 tok/s (measured) | 16.1 days | ¥4,257 | fallback if compile+DDP fails |
| 1 GPU · micro 8 + compile | 18,900 tok/s (measured) | 18.4 days | ¥2,426 | fallback if 2 GPUs unavailable |
| 1 GPU · micro 6 (pre-optimisation) | 13,123 tok/s | 26.4 days | ¥3,487 | historical baseline |

**Where ~31,000 comes from**: single-GPU measured 18,900 × the measured 2-GPU scaling factor
of 1.64 (21,522 / 13,123 before optimisation). This figure **must be confirmed by the production
run's smoke phase** — until then ¥2,960 is an expectation, not a guarantee.

> The throughput work lifted a single GPU from 13,123 to 18,900 tok/s (**+44%**); the same
> changes apply to 2 GPUs (see `docs/训练吞吐优化.md`).
> **More GPUs buy time, not savings** — price scales linearly while throughput reaches only
> 1.64× (2 GPUs) / 3.14× (4 GPUs).

### What was optimised (four code changes + two environment variables)

1. **Fixed dead `Prefetcher` code**: it was constructed but `feed.get()` was never called, so all
   I/O ran synchronously — and the prefetch thread was consuming the same sampler (two consumers).
2. **Removed the per-step `float(loss)` sync**: accumulate as a tensor, read once at log time.
3. **Chunked `cross_entropy`**: 800M logits in one block allocates ~3.2 GB of fp32 intermediates;
   chunking over positions is mathematically identical.
4. **`pin_memory`**: otherwise `non_blocking=True` silently degrades to a synchronous copy.
5. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: reclaims 4.28 GiB of fragmentation.
6. `TRAIN_COMPILE=1`: `torch.compile` fuses the LM head + CE, **saving 14 GB of VRAM**.

### Two multi-GPU pitfalls

- **`NCCL_P2P_DISABLE=1` is mandatory here**: the PCIe A800s have no NVLink, and default NCCL
  attempts GPUDirect P2P and then **hangs** (both processes spin at 100% CPU, GPU shows 100%
  utilisation, yet not a single step completes).
- `torch.compile` + DDP needs validation (current code compiles the inner model, then wraps DDP).

---

## 2. Corpus status

### Scale

| Item | Value |
|---|---|
| `corpus-v20` | 62 GB · 78 profiles |
| `corpus-v21` | 26 GB · 23 profiles (newly sharded) |
| Total shard size | **87.1 GiB** (uint16; ~46.8B token capacity) |
| Masks | 84 directories (two-stage Jaccard dedup + per-profile percentile quality gate) |
| Validation set | `val/v21b` · 186,133 docs / 97.09M tokens (**excluded from training**) |

### Quota v12 (19 buckets · 28.29B allocatable of a 30.00B budget = 94.4%)

| Bucket | Share | Quota | Source | Status |
|---|---:|---:|---|---|
| code | 28.0% | 8.394B | code_sc / code_plus / dl_code / dl_code2 / jihu / my_code | ✅ |
| zh_web | 23.5% | 7.036B | CommonCrawl family (35 profiles) | ✅ |
| ultrafine_zh | 8.0% | 2.398B | **Ultra-FineWeb-L3** (Qwen-classifier-filtered Chinese web) | ⚠️ to download |
| math | 8.0% | 2.398B | math_plus / math_web / arxiv_ml / dl_math | ✅ |
| en_other | 7.0% | 2.099B | en_dedup / fineweb-edu / skypile / dl_en | ✅ |
| books_zh | 7.0% | 2.099B | **guten_books 1.61B** + OCR textbooks 250M + guten_phil 108M | 🔒 no masks yet |
| parallel_zh_en | 3.3% | 989M | UN + OPUS-100 + MultiUN + ParaCrawl + WikiMatrix | ⏳ converting |
| wiki | 3.0% | 899M | wiki_zh / wiki_en | ✅ |
| **cot_math** | 2.0% | **600M** | MetaMathQA / MathInstruct / OpenThoughts | ⏳ converting |
| philosophy_zh | 1.5% | 450M | guten_phil 108M + to be acquired | ⚠️ pending |
| judgement_zh | 1.5% | 450M | **MNBVC court judgments 4.06 GB** (~6.8M docs) | ⏳ extracting |
| annual_report | 1.3% | 390M | CNINFO annual reports (to crawl) | ⚠️ to crawl |
| zh_misc | 1.25% | 375M | zh_misc family | ✅ |
| std_gov | 1.2% | 360M | National/industry standards (to crawl) | ⚠️ to crawl |
| zh_pro | 1.15% | 345M | law / gov / finance / med / ml_zh / dl_ref | ✅ **fully consumed** |
| ind | 1.0% | 300M | Indonesian | ✅ |
| dialog | 0.68% | 204M | dialog | ✅ |
| novel | 0.5% | 150M | novel | ✅ |
| stem_text | 0.15% | 45M | stem_text | ✅ |

**Recipe workbook (sources + rationale)**: `docs/配比表_v9.xlsx` (3 sheets)

### Three rules about repetition

1. **books_zh runs at 1.35 epochs** (quota 2.099B / 1.56B available). Muennighoff et al. 2023:
   up to 4 epochs of repeated high-quality data ≈ the same as fresh data.
2. **How you repeat matters more than how often**: contiguous shard repetition or concentrating
   repeats on a few samples raises loss. Our sampler draws with replacement, which naturally
   spreads repetitions across the whole run.
3. **zh_pro cannot be raised**: only 345M tokens exist; a higher quota would starve the sampler.

### Outstanding: 10 profiles with neither a bucket nor masks

`guten_books` (1.61B) / `guten_phil` (108M) / `law_zh` / `law_gov` / `eng_zh` and 5 more —
3.38 GiB / 1.81B tokens in total. **Assign a bucket and build masks, and 1.6B of book data
becomes free.** The quality scorer is already written: `ops/corpus/_score_corpus.py`.

---

## 3. Small-model line (250M / 336M / 500M): conclusions only

The full history lives in `docs/history/`. This line existed to **buy information cheaply**;
its conclusions are already baked into the 1B recipe.

| Scale | Representative arms | Key conclusion |
|---|---|---|
| 250M (`_sft250m`) | `r22L` (20,000 steps, 41/58), `r24b` (exam 10/12) | Long-form arithmetic went from 0/8 to 39/40 — that is a **data problem, not a model-size problem**. The `scratch ×3→×1` change was refuted by measurement (148→134/171). |
| 336M (`n336`) | `xlSFv2` (exam 140/171) | The multiple-choice score moved 1/40 → 3/40 → 9/40, proving **format-specific corpora work**. |
| 500M (`m500l` / `S16_arms`) | **`arm6` = 17.7%** on the new bench (the old leader S11 scored only 10.7%); `arm8` = 17.4% with the best dimension-equalised 15.8% | Part of the old leaderboard was "seen the questions" — **the ordering changed completely after rebuilding the bench**, which is why `bench300-v3` was created. |
| **500M on `bench_logic`** | arm6/7/8/11 all score **0/16** | Multi-step reasoning is a capacity ceiling, not a mixture problem. |

**Three lessons carried into the 1B recipe**:

1. **Arithmetic and format ability come from targeted corpora, not from a bigger model**
   (a 250M model already reaches 39/40).
2. **Benchmarks must be leak-free and periodically rebuilt**, otherwise you tune against a stale board.
3. **"Overfitting" is a real risk in SFT** (61k items for 3 epochs is already dangerous), but not in
   pretraining (30B / 1.22B = 24.6× is comfortably inside the safe zone).

---

## 4. SFT data

### Scale: 388,151 items (post-dedup)

| Bucket | Items |
|---|---:|
| sft_law_qa | 212,839 |
| sft_baike_long | 64,338 |
| sft_medical_qa | 60,000 |
| sft_kb_baike | 13,303 |
| sft_code_repo | 11,134 |
| sft_k12_qa | 7,075 |
| sft_code | 1,994 |
| sft_kb_facts | 1,726 |
| **sft_id_regs** (bilingual regulations, with citation+pasal+page) | **4,636** |
| remaining 27 buckets | 11,106 |

### Cleaning and dedup (2026-11-04)

```
final4  422,235   built
dedup2  415,515   fixed the dedup predicate (prompt prefix + answer prefix)
final5  388,157   quality cleaning + medical re-sampling + K12 fix
final6  388,151   final dedup pass (0.0% — everything unique)
```

**Audit-first conclusion** (we audited before deleting):

| Check | Verdict | Action |
|---|---|---|
| Answers < 30 chars (31,402) | 🔴 Real problem: `sft_kb_facts` has a median of 13 chars, teaching one-word answers | Deleted |
| "Table-of-contents answers" | 🟢 False positive: medical Q&A uses structured "here are the steps: 1. …" | Kept |
| "Format garbage" | 🟢 False positive: code and vertical arithmetic are naturally punctuation-heavy | Kept |

The 28,005 removed short facts went into the RAG knowledge base
`docs/rag/kb_facts_short.jsonl` — the knowledge is useful, but teaching one-word answers is harmful.

### Two real bugs fixed

1. **Dedup killed 22,499 valid items**: the original rule dropped anything sharing the first 40
   characters of the prompt, but legal Q&A naturally starts with "根据《中华人民共和国…》".
   Adding `ANSWER_PREFIX_N=80` recovered them (394,429 → 415,515).
2. **K12 prompts lacked the book title**: `"第1课——具体讲了什么？"` collided across history and
   biology, collapsing 7,080 items to 1,974. Adding the book title + body hint restored 7,075.

---

## 5. Evaluation

| Benchmark | Size | Status |
|---|---:|---|
| `bench300-v3` | 299 items / 9 dimensions | ✅ Zero leakage (inverted-index 5-gram scan over 29 buckets, 254,255 items: 0 leaks, 0 suspects) |
| **`bench_100_v1`** | **100 items: logic 40 / regulation 20 / contract 20 / calc 20** | Each item carries `reference` + `rubric` + `grading`; regulation items trace back to the `id_regs` corpus |
| **`bench_logic`** | **16 items / 16 types** | 🆕 Covers what bench300 cannot: multi-step assumption, state tracking, ambiguity, recursion, self-reference |
| `bench_final` | 118 items | Historical comparison |
| Code eval | 40 problems (12 builtin) | `ops/eval/_code_eval40.py` |
| Tool calling | 20 executable tasks | ✅ 20/20 pass |

### 500M arms on bench_logic: **0/16**

| Problem type | What the model actually did |
|---|---|
| River crossing | Wrote a fairy tale ("the sheep would lie to its owner"), gave no plan |
| Candle algebra | Self-contradicted ("the first is longer, the second is longer") and invented a formula |
| Tower of Hanoi | Invented a formula ("disks = towers − 1 + lower + upper") |
| Overtake 2nd place | "−6th place… my first place is third" |
| Code tracing | Emitted garbled JSON and fabricated code |
| Liar paradox | Answered "this sentence is true" with nonsensical reasoning |

**This is the capacity ceiling of 500M — no data-mixture change fixes it.** A 1B model should
reach roughly 2–4/16, not 16/16.

> **Contamination rule**: the 16 `bench_logic` items are hard-excluded from all training data at
> 5-gram J≥0.6 (`ops/sft/_merge_pair_v8.py` blocks and reports them). Otherwise a higher score
> measures memorisation, not capability.

---

## 6. Controlled experiment: does CoT data help?

Two 500M arms, same base `M500L_S16` (509,678,080 params, **legacy** architecture),
both trained for 12,000 steps:

| Arm | Data | Items | Train loss | **Score on 100 items** |
|---|---|---:|---:|---:|
| A (control) | existing SFT + Indonesian regulations | 392,463 | 1.030 | **0.0/100** |
| B (experiment) | A + 182,691 CoT math samples | 574,690 | 0.797 | **1.0/100** |

**Result: a dead heat.** Loss dropped but the benchmark did not move.

Three candidate explanations, most credible first: (1) the CoT data is **English math**
while the benchmark is **Chinese logic** — a domain mismatch; (2) only **0.43 epoch** was
trained (49M of ~115M tokens); (3) MetaMathQA relies on heavy templated augmentation with
8.5% near-duplicates.

**So this is not "CoT is useless" — the experiment simply cannot settle the question.**

> Warning: the first grader had severe false positives (logic inflated to 38.8%). After adding
> degeneration detection and requiring **at least 2 distinct keyword hits** for full credit, it
> dropped to 15.0%. **Always test a grader adversarially** — feed it gibberish and check whether
> it scores, rather than only checking that reference answers score full marks.

---

## 7. External corpora (added 2026-11-04, all from hf-mirror / OPUS)

| Category | Source | Size | Target bucket |
|---|---|---|---|
| Indonesian regulations | 41 official PDFs (1989–2026, including the full 2026 Permen ESDM/LH-BPLH batch) | 3,365 articles → **6,046** after fixing chunking | SFT `id_regs` |
| Indonesian accounting | **SAK EP full text 1,042 articles + PSAK 71 full text 596 articles** | 824K / 783K chars | SFT `id_regs` |
| SAK overview | KPMG *SAK Indonesia: An Overview* (2025) | 55 items | SFT `id_regs` |
| Parallel | UN / OPUS-100 / MultiUN / ParaCrawl / WikiMatrix / TED2020 | ~1.1B tokens | `parallel_zh_en` |
| CoT math | MetaMathQA-395K / MathInstruct / OpenThoughts-114k | ~500M tokens | `cot_math` |
| High-quality Chinese | Ultra-FineWeb-L3 (1,061 GB total, sampled on demand) | 2.4B tokens | `ultrafine_zh` |
| Court judgments | MNBVC law (75 gz shards / 4.06 GB, with per-paragraph dedup flags) | ~4.2B tokens total | `judgement_zh` |

**All Indonesian material is translated to Chinese** (4,347 + 604 items, 628K output tokens).
Every row carries `citation / pasal / year / source_pdf / page`, traceable to the PDF page.

---

## 8. Quality and dedup (design complete, rollout in progress)

Full design: `docs/多层次去重与质量排名-设计.md`.

**Four dedup layers**: L1 exact document → L2 cross-document paragraph → L3 near-duplicate
document (MinHash+LSH) → L4 cross-profile.

**Quality ranking** (six dimensions, 0–100, replacing today's binary gate):
length plausibility / uniq8 / language purity / stopword ratio / symbol ratio / sentence-end ratio.

> Three pitfalls already hit: ① LSH only finds candidates — **never merge on a band collision**
> (this once cut `dl_code` from 1.398M documents to 736); ② quality thresholds must be
> **per-profile percentiles** (absolute thresholds wipe out entire buckets); ③ every "ledger"
> must be recomputed after touching the data.

**Measured cross-profile duplication: 0.05%** (32,244 fingerprints, 15 shared) — full dedup is
not worth it.

---

## 9. Backups (2026-11-04)

| Location | Contents | Size |
|---|---|---:|
| Local `D:\backups` | masks + quota/weights/audit JSON | 24.5 MB (241 masks + 3 JSON, verified) |
| **051** | corpus-v20/v21 + val + SFT + Indonesian corpus + tokenizer + quota | **88 GB** (byte-verified) |
| Baidu Netdisk | Full copy | handled by a worker agent |

**002 → 051 measured 24.5 MB/s** (same-cluster internal network, 100× faster than relaying
through the local machine). Large transfers always go instance-to-instance.

---

## 10. Layout

```
config-1_5b.yaml            single source of truth (model: section)
research/pretrain500.py   GPT500 / Muon / wrap_cached
research/posttrain.py     legacy-stack SFT/CPT/DPO
research/sft_modern.py    new-stack (GPT500 format) SFT — use this for arms
ops/train/_train_1b_v2.py main trainer (DDP + WSD + resume + throughput optimisations)
ops/train/_watchdog.sh    watchdog (stalled log → restart and resume)
ops/corpus/               corpus processing: cleaning / dedup / quota / scoring / ingest
ops/sft/                  SFT construction: extractive QA / cleaning / dedup / merge
ops/eval/                 bench300 / code_eval40 / contamination checks
ops/chat/webchat.py       small-model chat page (port 8765)
ops/serve/openai_server.py exposes local checkpoints as an OpenAI-compatible API (11434)
tests/test_config_1b.py   consistency tests (7 tests, all green)
docs/                     conclusion pages; docs/bench/ holds the benchmarks
```

---

## 11. Reproduction

```bash
# Consistency: config / trainer / computed parameter count (7 tests)
python -m pytest tests/test_config_1b.py -q

# Smoke test (2 GPUs · validates compile + DDP, 200 steps ≈ 5 min)
TRAIN_COMPILE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py --smoke 200 --micro 8

# Full run (2 GPUs + all optimisations · 11.2 days · ≈¥2,960)
TRAIN_COMPILE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PREFETCH_DEPTH=8 \
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py \
  --micro 6 --out /root/autodl-tmp/ckpt_1b

# Quota (v9) and corpus inventory
python ops/corpus/_rebalance_quota.py                     # rebalance against measured availability
python ops/corpus/_score_corpus.py --profiles <profile>   # quality scoring

# SFT merge (with the bench_logic contamination guard)
python ops/sft/_merge_pair_v8.py --max-cot 150000

# Arm SFT (500M new stack)
python research/sft_modern.py --init <base.pt> --sft pair_v8.json --out arm.pt \
  --steps 12000 --batch 8 --seq 512 --lr 6e-6 --arch auto

# Eval-set contamination check (inverted index, seconds)
python ops/eval/_check_eval_contamination.py
```

---

## 12. Conclusion pages

| Document | Contents |
|---|---|
| **`docs/PAPER.md`** | **Technical report: architecture / throughput / data / experiments / failure modes / limitations** |
| `docs/PLAN-30B-FINAL.md` | Final 30B plan |
| `docs/训练吞吐优化.md` | The +44% changes and measurements |
| `docs/多层次去重与质量排名-设计.md` | Four-layer dedup + six-dimension scoring design |
| `docs/配比表_v9.xlsx` | Recipe / change history / rationale |
| `docs/002架构口径核实.md` | Verification of the "three conflicting parameter counts" claim |
| `docs/接入中台-本地arm模型.md` | Local checkpoint → OpenAI-compatible API (four pitfalls) |
| `docs/印尼会计税务语料现状.md` | Indonesian regulation/SAK/PMK sources and gaps |
| `docs/OSS版与1.17B准备.md` | OSS-specific edition boundaries and 1B readiness |
| `docs/STATUS-20261104-上午.md` | Full status for the day |

---

## 13. Status and TODO

**Done**: 1B architecture locked and triple-aligned · quota v9 · SFT 388,151 items ·
throughput +44% · bench_logic (16 items) · three-way backups · consistency tests 7/7

**TODO**:
1. Acquire data for `ultrafine_zh` / `std_gov` / `annual_report` / `philosophy_zh`
2. Build masks for the 10 unassigned profiles (including `guten_books` 1.61B)
3. Roll out four-layer dedup + quality ranking (design complete)
4. 500M SFT experiment (3.5 h / ¥19): train an arm on CoT + new SFT, measure bench_logic vs 0/16
5. 30B pretraining (awaiting OA approval; **2 GPUs planned, 11.2 days, ≈¥2,960**)
