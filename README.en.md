# Training a Transformer from Scratch

The whole stack is implemented here without a modelling framework — tokenizers, sharded corpus
pipeline, attention, optimizers, training loop. It started from a 1,295,872-parameter toy and
grew to a **1.5B-parameter** model.

> **Canonical configuration (locked 2026-11-05)**: the main experiment is **1,513,627,776**
> (`d2304 / L28 / h16 / kv4 / hidden5120 / max_seq 4096`), trained on **31B tokens** for the v1.0 delivery, plus a self-funded **15B** continuation (46B total).
> The older 1.2207B (d2048/L28), 1.171B (L24/kv2) and 1.03B (d1536/L32) figures in historical
> documents are **obsolete**. The single source of truth is the `model:` section of
> `config-1_5b.yaml`; the trainer reads it at startup (`_model_arch()`).
> The current fact baseline (single source of truth) is `docs/事实基线与口径.md`.
>
> **Every number has a provenance**: `docs/*.md` are conclusion pages, `docs/evidence-*/` holds
> raw JSON, `ops/**` holds runnable scripts. Numbers without a source — or numbers that disagree
> between two documents — are not written here.

---

## 1. Main experiment: 1.5B architecture and training config

| Item | Value |
|---|---|
| Parameters | **1,513,627,776** (asserted at runtime in `tests/test_config_1b.py`) |
| Shape | `GPT500(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120, max_seq=4096, modern=True, tie=True)` |
| FFN / norm / positions | SwiGLU; RMSNorm + QK-Norm; RoPE; tied embeddings |
| Optimizer | AdamW fused, β=(0.9, 0.95), wd 0.1, clip 1.0 |
| Precision | bf16 autocast + fp32 master weights |
| LR schedule | 3e-4, warmup 2000, **WSD** (`stages: 0.75,0.93`: base 75% → mid 18% → decay 7%) |
| Global batch | **micro 3 × seq 4096** × accum 1 × **world 2** = **24,576 tokens/step** (12,288 per GPU). The product is **unchanged** from the old `micro 6 × seq 2048`, so the LR 3e-4 / warmup 2000 calibration still holds — **no re-tuning** |
| Target | **31B tokens** (data/param ratio **20.48×**, near Chinchilla-optimal); 46B after the 15B continuation (30.4×)timal ≈20×) |
| Steps | **1,261,393** (31e9 ÷ 24,576; +610,352 for the continuation) |

### Throughput and cost

**The planned configuration is 2 GPUs with all optimisations** (2×A800 PCIe, DDP, `TRAIN_COMPILE=1`).

| Item | Value | Provenance |
|---|---|---|
| VRAM per GPU | **67.7 GB** | **measured** (`seq4096×micro3` is **identical** to `seq2048×micro6`) |
| 2-GPU throughput | **20,548 tok/s** | **measured** (800-step steady state) |
| Old 1-GPU throughput | 14,525 tok/s | measured (`seq2048×micro6`) |
| `torch.compile` + DDP | **works** | verified on 2 GPUs |
| 2-GPU projection | **23,821 tok/s** | **projection** (1 GPU 14,525 × 1.64) |
| 31B wall clock | **17.5 days / ¥4,608** | based on the measured 20,548 tok/s; +15B continuation ≈8.5 days |

> **Read the labels**: 17,229 is measured but still ramping; **23,821 and 21.9 d / ¥5,772 are
> projections** and must be re-checked against the steady-state smoke run before training starts.
> The 29.7× data/param ratio is **deliberately** over-trained (good for inference), not a mismatch.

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
- `torch.compile` + DDP: **verified working on 2 GPUs** (2026-11-05 smoke, runs past step 50
  without hanging).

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

### Quota v14 (19 buckets · exactly 100%)

| Bucket | Share | Quota at 31B (v14.16) | Source | Status |
|---|---:|---:|---|---|
| code | 28.00% | 12.600B | code_sc / code_plus / dl_code / jihu / my_code | ✅ |
| **ultrafine_zh** | **19.17%** | **8.627B** | **chinese-fineweb-edu** (opencsg, 15 GB downloaded → 8.7B tokens; 96.7% Chinese, uniq8 0.997, **0.0%** overlap with `zh_web`) | ✅ |
| zh_web | 15.45% | 6.953B | CommonCrawl family (35 profiles) | ✅ |
| math | 10.00% | 4.500B | math_plus / math_web / arxiv_ml / dl_math | ✅ |
| **books_zh** | **8.50%** | **3.825B** | guten_books 1.61B + OCR textbooks + guten_phil | 🟡 need ~1.9B more |
| en_other | 5.00% | 2.250B | en_dedup / fineweb-edu / skypile / dl_en | ✅ |
| wiki | 4.00% | 1.800B | wiki_zh / wiki_en + zh.wikipedia dump | 🔄 topping up |
| annual_report | 1.30% | 0.585B | MNBVC annual reports | 🔄 downloading |
| zh_misc | 1.25% | 0.563B | zh_misc family | ✅ |
| judgement_zh | 1.20% | 0.540B | MNBVC court judgments | ✅ |
| zh_pro | 1.15% | 0.518B | law / gov / finance / med / ml_zh | ✅ |
| cot_math | 1.00% | 0.450B | MetaMathQA / MathInstruct + Chinese business CoT | ✅ |
| ind | 1.00% | 0.450B | Indonesian + id_regs | ✅ |
| parallel_zh_en | 0.73% | 0.329B | UN / OPUS-100 / MultiUN / ParaCrawl | ✅ |
| dialog | 0.70% | 0.315B | dialog + MNBVC qa/zhihu | 🔄 |
| std_gov | 0.50% | 0.225B | national standards (not crawled yet) | ⚠️ |
| novel | 0.50% | 0.225B | novel | 🟡 |
| philosophy_zh | 0.40% | 0.180B | guten_phil + classical Chinese | 🟡 |
| stem_text | 0.15% | 0.068B | stem_text | ✅ |

**New measured supply**: chinese-fineweb-edu **8.7B** + zhwiki **3.1B** + MNBVC qa **2.5B** +
annual reports **1.2B** + local statutes 9.43M = **+15.5B** (45B-era figure, void since 2026-11-06); the 31B recipe needs
that, i.e. **13B surplus**.

**Recipe workbook (sources + rationale)**: `docs/配比表_v14.xlsx` (6 sheets: quota / change
history / gaps / architecture comparison / eval results / rationale)

### Three rules about repetition

1. **books_zh runs at 2.45 epochs** (quota 3.825B / 1.56B available) — above the 2-epoch cap,
   so more book sources must bring it to ≤1.5. Muennighoff et al. 2023: up to 4 epochs of
   repeated high-quality data ≈ the same as fresh data, but returns diminish.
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
   pretraining (45B / 1.514B = 29.7× is **deliberate** over-training, not a mismatch).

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
| Tool calling | **86 items** | bench300-v3 agent 14 + bench_final agent 12 + tool-call grading 30 + `tool_ladder` 30 |
| **Grading (current)** | **DeepSeek judge** (`ops/eval/_judge_bench100.py`, ≈¥0.7 / 200 items) | **keyword grading is retired** (it scored 0 as 13 — 13× inflation) |

### 500M arms on bench_logic: **0/16**

| Problem type | What the model actually did |
|---|---|
| River crossing | Wrote a fairy tale ("the sheep would lie to its owner"), gave no plan |
| Candle algebra | Self-contradicted ("the first is longer, the second is longer") and invented a formula |
| Tower of Hanoi | Invented a formula ("disks = towers − 1 + lower + upper") |
| Overtake 2nd place | "−6th place… my first place is third" |
| Code tracing | Emitted garbled JSON and fabricated code |
| Liar paradox | Answered "this sentence is true" with nonsensical reasoning |

**This is the capacity ceiling of 500M — no data-mixture change fixes it.** A 1.5B model at 45B
should reach roughly **2–4/16**, not 16/16 (MiniCPM4 used 8T tokens; we are at **1/178** of it).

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
> **All of the above is still keyword grading and is retired**: under the DeepSeek judge the two
> arms really score **0.0 / 1.0** (`docs/两臂人工判分与结论.md`).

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

# Smoke test (2 GPUs · validates compile + DDP / VRAM / throughput; 200 steps ≈ 5 min; passed 2026-11-05)
TRAIN_COMPILE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py --smoke 200 --micro 3 --seq 4096

# Full run (2 GPUs + all optimisations · 45B · 21.9 days · ≈¥5,772 — projected, pending steady state)
# WSD fork: pass the FULL `--steps 1831054`; stopping at 1,702,880 would decay early
TRAIN_COMPILE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PREFETCH_DEPTH=8 \
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py \
  --tokens 45000000000 --micro 3 --seq 4096 --steps 1831054 --out /root/autodl-tmp/ckpt_15b

# Quota (v14) and corpus inventory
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
| **`docs/事实基线与口径.md`** | **Single source of truth (architecture / training / measured numbers / quota v14 / grading)** |
| **`docs/PAPER.md`** | **Technical report: architecture / throughput / data / experiments / failure modes / limitations** |
| `docs/文档对齐报告-20261105.md` | Per-file record of this documentation alignment pass |
| `docs/PLAN-30B-FINAL.md` | **Historical**: final 30B / 1.22B plan (obsolete, kept for history) |
| `docs/训练吞吐优化.md` | The +44% changes and measurements (measured on the 1.22B architecture) |
| `docs/多层次去重与质量排名-设计.md` | Four-layer dedup + six-dimension scoring design |
| `docs/配比表_v14.xlsx` | Recipe / change history / architecture comparison / eval results / rationale |
| `docs/002架构口径核实.md` | **Historical**: verification of the "three conflicting parameter counts" claim (1.2207B era) |
| `docs/接入中台-本地arm模型.md` | Local checkpoint → OpenAI-compatible API (four pitfalls) |
| `docs/印尼会计税务语料现状.md` | Indonesian regulation/SAK/PMK sources and gaps |
| `docs/OSS版与1.17B准备.md` | OSS-specific edition boundaries and 1B readiness |
| `docs/STATUS-20261104-上午.md` | Full status for the day (historical snapshot) |

---

## 13. Status and TODO

**Done**: 1.5B architecture locked (1,513,627,776) and triple-aligned · 45B budget with
micro 3 / seq 4096 (1,831,054 steps) · 2-GPU smoke passed (compile+DDP works, 67.7 GB/GPU) ·
quota v14 (19 buckets, 100%) · SFT 388,151 items · grading switched to the DeepSeek judge
(the 13.0/100 claim retracted) · three-way backups · consistency tests 7/7

**TODO**:
1. Top up `ultrafine_zh` / `std_gov` / `annual_report` / `philosophy_zh` (new supply is +15.5B,
   only 2.5B is needed)
2. Build masks for the 10 unassigned profiles (including `guten_books` 1.61B)
3. Roll out four-layer dedup + quality ranking (design complete)
4. Measure steady-state throughput (17,229 tok/s is still ramping; 21.9 d / ¥5,772 is a projection)
5. **45B pretraining** + WSD fork (run to 93% ≈ 1,702,880 steps → kill → save stable;
   pass the full `--steps 1831054`)
