# Training a Transformer from Scratch

The whole stack is implemented here without a modelling framework — tokenizers, sharded corpus
pipeline, decoder-only Transformer, training loop, evaluation harness — and grows from a
1,295,872-parameter toy to a **1B** dense model. Every number below is produced by a script
that ships with the repository.

**Status (2026-11-01).** On the 500M line the best arm is now **`arm11`**: **19.7%** item-wise /
**17.2%** dimension-equal on the new zero-leakage bench `bench300-v3` (299 items, greedy decoding).
Older "best" claims — `arm6` 17.7% on the new bench and `M500L_S11` 34.5% on the 118-item final —
are from a different ruler (see §5 and `docs/eval/臂对照-20261031.md` §0). The corpus is
`corpus-v20` at **33,026,524,661 tokens**, reconciled against the disk shard by shard. The main
experiment — **1B dense** — is specified but not launched: shape is **1.171B**
(`d=2048 / 23 layers / 16 heads / kv=2 / 65k vocab`), measured at **20,319 tok/s on one A800 and
30,361 tok/s on two (75% DDP efficiency) ⇒ ~11.4 days for 30B tokens**. On the v21 quota route,
**quality masks are complete for 35/35 profiles** and **near-duplicate dedup has been applied and
the quota re-balanced** (`docs/v21-配额与掩码-30B.md`). Sources are given per number (`docs/…`
conclusion pages, `docs/evidence-*/…` raw JSON, `ops/…` the reproducing script); numbers we
cannot source are marked pending rather than guessed.

## 1. The main experiment: 1B architecture and configuration

The headline run is 1B, not 500M. The 250M/336M/500M line is closed (Section 5).

| Item | Value |
|---|---|
| Parameters | **1.171B** (23 layers; counted with `numel()`, not estimated) |
| Shape | `GPT500(vocab=65536, d=2048, n_layer=23, n_head=16, n_kv=2, modern, tie)` |
| FFN / norm / position | SwiGLU; RMSNorm with QK-normalisation; RoPE; tied embeddings |
| Optimiser | Muon for matrix parameters, AdamW for embeddings and scalars |
| Budget | **30B tokens** (v21 quota) |
| Throughput (measured, 002 / A800 80G) | **13,474 tok/s at bs=2 → 20,319 at bs=6** on one card; **30,361 tok/s** on two (DDP) |
| DDP efficiency / wall clock | **75%** ⇒ **30B ≈ 11.4 days** (20.6B ≈ 7.9 days) |
| Not adopted | `torch.compile` buys only **+4%**; `flash-attn` is **unnecessary** — `F.scaled_dot_product_attention` already dispatches to the FlashAttention-2 kernel |
| Staging | base **75%** / mid **18%** / decay **7%**; LR 1.0× / 0.2× / linear→0; mid: maths ×2, code ×1.5, books ×3 |

Shape and parameter count: `docs/gpu-training/1B-预训练.md` §0.1. Throughput and wall clock come
from scripts that actually ran on 002 — `ops/eval/_bench_1b_sweep.py` (bs × compile sweep) and
`ops/eval/_bench_1b_ddp.py` (`torchrun --nproc_per_node=2`; its last line prints the 30B day
count). The flash-attn conclusion is in the header of `_bench_1b_sweep.py`. Staging: same note §3
and `tab:stages`, implemented in `ops/train/_stage_schedule.py`.

> ⚠️ **Known inconsistency:** `config-1b.yaml` and the `ARCH` constant at
> `ops/train/_train_1b_stream.py:42` (plus `tests/test_config_1b.py`) still encode the **old**
> 1,031,906,816 / d1536 / 32-layer shape. The 1.171B figure above is what 002 measured. Config and
> tests need a coordinated change; this pass aligned documentation only.
> The old 「35,100 tok/s / 6.8 days / 20.6B」 numbers are retired — that was the 1.03B shape, never
> reproduced on 002.

Two details are load-bearing rather than cosmetic. Mixture weights are per **token**, not per
shard — a web shard is 900 MB and a book shard 20 MB, so shard-count weighting would inflate the
book share ~45×, precisely the axis the recipe claims to move. And shard order is drawn by
exponential race ($O(n\log n)$, one sort), not by a roulette redraw every step. **The staged
recipe is free, not validated**: the three-arm control (250M/336M, 1B tokens per arm, BPB, 2%
threshold) has not run, so no effect size is claimed (`docs/分期训练与算力取舍.md` §4).

## 2. Corpus v20

`33,026,524,661 tokens · 78 profiles · 128 shards · ledger == disk shard by shard (+0) · no
symlinks · cross-profile document-level exact duplicates: 0 over 70,500,225 documents`. v20 is
v19 with every shard hard-linked plus a code append (per-shard ledger check).

| Block | Share | Tokens (same ledger) | Note |
|---|---:|---:|---|
| Chinese web and other | 53.2% | 17.59B | skypile sliced on two machines, news, zh_extra |
| Code | 34.9% | 11.51B | 10.04B new starcoderdata + code_plus / cpp_plus_dd |
| Mathematics | 6.5% | 2.15B | math_arxiv / math_numina / math_web |
| English | 2.1% | 0.68B | en_dedup |
| Fiction / encyclopaedia / dialogue | 1.2% / 1.2% / 0.7% | 0.40B / 0.40B / 0.22B | |
| **Books** | **0.2%** | **0.08B** | the binding deficit; OCR is the only route |

Shares: `docs/corpus-v20-审计结论.md` §1; the token column is the same ledger as `tab:v20`.

**Deduplication is clean at document level.** A 64-bit blake2b hash of every document, compared
across all 78 profiles over **70,500,225 documents, returns zero collisions**
(`docs/evidence-20261028/xdrop_v20.json`) — including the two profiles holding one web crawl
sliced on two machines (`skypile_worker`, 5.57B; `skypile_019`, 5.55B), whose shard intervals do
not overlap. For code, the exact, template and degeneracy passes take **10,510,608,196 →
10,043,724,557 tokens (95.52% retained)**, and the near-duplicate pass then finds only **313
more documents (0.009%)**: upstream `starcoderdata` is already deduplicated
(`ops/serve/_worker_chat.py`, `STATS["dedup"]`).

**What survives is markup, not content.** One 8-gram instrument, six scopes (six 2000-token
windows per shard, 1,536,000 tokens):

| Corpus | Unique 8-grams | Repetition |
|---|---:|---:|
| old `corpus-65k` (what the small arms saw) | 0.7849 | **21.5%** |
| old `corpus-clean` | 0.9194 | 8.1% |
| **v20, all** | 0.9076 | **9.2%** |
| v20, code removed | 0.9471 | 5.3% |
| v20, code and `add_1027` removed | 0.9720 | **2.8%** |
| v20, code only | 0.8208 | 17.9% |

A 259-document, 45,042-sentence sample of the `add_1027` append (1.33B tokens) gives 2.4%
within-document repetition and 2.7% shared sentences, the most frequent shared "sentences" being
`\end{equation}` (476), `\begin{equation}` (297), `\begin{eqnarray}` (154). We run no sixth
deduplication round and do not strip code markup: it is natural frequency, and deleting it would
remove the structure the model should learn (`docs/corpus-v20-审计结论.md` §3). The same
instrument explains the "parrot" complaint: the persona instruction corpus is **52.4%
8-gram-repetitive** (214 files, 13,624,005 characters, 24.9% paragraph-level exact duplication,
§4), yet 20 short generations give 0–0.7% 13-gram hits and 0–2.3% in-output repetition,
indistinguishable from the neutral baseline (`docs/叙事能力与复读-实验结论.md` §2–3).

## 3. Measured operating points

| Measurement | Result | Setting |
|---|---|---|
| **Single-device throughput (1.171B)** | **13,474 (bs=2) → 20,319 (bs=6) tokens/s** | 002 A800 80G, `ops/eval/_bench_1b_sweep.py` |
| **Two-device DDP (1.171B)** | **30,361 tokens/s · 75% efficiency ⇒ 30B ≈ 11.4 days** | `torchrun --nproc_per_node=2 ops/eval/_bench_1b_ddp.py --bs 6` |
| `torch.compile` | **+4% only → not adopted** | same (1.171B @ bs6) |
| `flash-attn` | **unnecessary**, SDPA already dispatches FlashAttention-2 | header of `_bench_1b_sweep.py` |
| Two-device throughput (**old shape**) | 35,100 tokens/s, 66 GB/device | **1.03B shape** (d1536 / 32 layers) — retired, do not cite |
| Gradient checkpointing | **−9% (negative return, rejected)** | old 1.03B shape |
| accum 1 → 2 | **+17%** | old 1.03B shape (scheduling, not arithmetic) |
| KV cache | token-identical output; **1103 → 364 ms/token = 3.04×** | CPU, greedy, 32 generated tokens |
| Muon share of a step | **19%** | old 1.03B shape, five 2-D shapes, ~3,375 small launches |
| Batched Muon | **1.16× only** | same shapes stacked into `torch.bmm`, launches to ~75 |
| Newton–Schulz step cut | update direction moves by **up to 20%** | 5 steps as reference, 4/3/2 steps |

1.171B throughput: `ops/eval/_bench_1b_sweep.py` (bs × compile sweep) and `ops/eval/_bench_1b_ddp.py`
(whose last line prints the 30B day count), matching `docs/gpu-training/1B-预训练.md` §0.
The old-shape ablations are in `docs/分期训练与算力取舍.md` §1 and `ops/eval/_bench_1b_v3.py`,
and have **not been re-measured at 1.171B**. KV cache: `ops/eval/_kvcache_verify.py`, which prints
both timings and the token-identity check.

Three of these are **negative results about the optimiser**. Muon accounts for only 19% of a step;
batching it by shape, which should have been the dominant win, buys **1.16×** — the bottleneck is
the bf16 Newton–Schulz matmul volume, not launch count. Dropping NS from 5 steps to 3 is not free
either: the update direction moves by up to **20%**, which replaces the optimiser rather than
saving time (`ops/train/_bench_muon_*.py`; that JSON was written on the training box under
`/root/eval/` and is not in the repository).

## 4. The v21 plan

The route is **30.02B of quota + per-document masks**, no physical `corpus-v21` directory
(`docs/v21-配额与掩码-30B.md`); v20's 33.03B covers **1.10 epochs** of a 30B run — volume is fine,
composition is the open problem (`docs/post-training-data-plan.md` §3).

| Block | Scale / source | State |
|---|---|---|
| Mathematics top-up (`math_web` / AutoMathText) | score P50 = 0.43, a 0.35 threshold keeps the 16% with LaTeX | **v21 takes 2.60B** |
| Books via OCR | books are 0.2% of v20 — the one block re-weighting cannot conjure | **first batch merged**: 178 scanned books from `E:\_transfer\pack6\corpus_train` → **112 pass cleaning, 24.9M tokens**, folded into `books_zh` |
| XuetangX notes | 60 md / 2.6 MB; annealing plus knowledge-point extraction for QA | **pending**, quota not fixed |
| Chinese Wikipedia history / geography / archaeology | **147,065 articles → 165,932,472 tokens**; museums/heritage **20,581 → 18,614,238** | **ingested (002)** |

**2026-11-01 state of the quota machinery** — this is the authoritative layer:

1. **Quality masks complete for 35/35 profiles** (002 `/root/v21/masks/`); the earlier “31/35, 4 left”
   note is stale.
2. **Near-duplicate dedup applied, and it bites hard**: `md_code` −66.0%, `jihu_java` −98.2%,
   `cpp_plus_dd` −83.8%, `md_law` −83.6%. The quota was therefore **re-balanced over post-quality,
   post-dedup availability** (`ops/train/_quota_30b_plan.py` → 002 `/root/v21/v21_quota_30B.json`).
3. Post-dedup shares, five coarse buckets: **Chinese web 39.0% · code 35.5% · maths 9.6% ·
   English 7.8% · other 8.1%** (other includes Indonesian 1.0%, books 0.4%, chemistry 0.2%).
   These five buckets are **not** the twelve-category table and must not be added to it.
4. New corpora landed on 002: Indonesian **309M** (fineweb-2 `ind_Latn`), Gutenberg English books
   **1.61B** (13,551 books) + philosophy **108M** (855), LibreTexts chemistry/physics **48M**,
   OCR Chinese books **24.9M**.

The 1.6B annealing budget is allocated (`docs/evidence-20261029/corpus_sources.md` §7): Daizhige
history/collected works **0.70B**, Wikipedia history/geography **0.35B**, other Wikipedia
**0.30B**, v20 high-quality replay **0.18B**, Wikipedia museums/heritage **0.05B**, ctext
**0.02B**, total **1.60B**. Title lists (305,626 / 354,978 / 41,491 lines for the three scopes)
and the pull specification are in `docs/evidence-20261029/`. Two risks are recorded rather than
discovered late: **36.4% of Chinese Wikipedia entries are under 200 characters**, and classical
Chinese at 45% of the mix would push a 1B model into a literary register; both mitigations are in
`corpus_sources.md` §8.

## 5. The small-scale line (250M / 336M / 500M): conclusions only

| Conclusion | One-line evidence | Entry point |
|---|---|---|
| **Perplexity cannot select a tokenizer** | BPB and compositional orderings disagree, with a sign that flips across accounting conventions; at the larger tier **no pair of 15 tokenizers is separable** at $t\ge3$ | `paper/paper.tex` `sec:trackA`, `paper/tables.md` |
| **The modern stack is worth ~0.2 nat** | `A1` (modern+Muon, 500,761,600) beats `A2` (legacy+AdamW, 509,678,080) by **0.246 / 0.193 / 0.204 nat** at 0.5/1.0/1.5B tokens, all three languages winning — a midpoint reading, not an endpoint | `docs/reports/训练报告.md` §3.3 |
| **A data curriculum lifts 336M, then saturates** | `L6`: **31.9%** midterm / **23.2%** final, against 15.8% / 7.1% pre-curriculum; further rounds stop at 63–64 on 201 unseen items | `docs/bench/补课四轮总账.md` |
| **Safety and small talk share one mouth** | `L6` scores **13/24** on safety but greets with "dial 120"; capping safety at 4.5% gives **0/24** and no tic | same, §6 |
| **`arm11` is the current best arm** | New bench (299 items, greedy, zero leakage): **19.7% item-wise / 17.2% dimension-equal**, safety **17/49**. `arm10b` 19.1%, `arm6` 17.7%; `M500L_S11` only **10.7%** on the same bench | `docs/eval/臂对照-20261031.md` §0/§1 |
| **A 500M arm beats an external 0.8B base** | `M500L_S11`: **34.5%** dimension-equal on the 118-item final against 29.8% (midterm 26.2% vs 52.9%) — ⚠️ **historical ruler** (old judge; S11 is 10.7% on the new bench) | `docs/bench/排行榜.md`, `tab:current` |
| **On-device is viable below 0.5B** | 336M arms decode at **6.9–8.0 tokens/s**, ~2.45 GB resident; a 0.8B instruct model manages **0.48 tokens/s** | `docs/bench/效率-本机.md` |

> **Ruler warning**: the two rows above use *different* benches (new 299-item vs the 118-item
> final) and must never be placed in one leaderboard. Every score needs bench + decoding regime +
> aggregate; see `docs/eval/臂对照-20261031.md` §0.

## 6. Repository layout

```
train.py       toy training entry point (char / BPE, reads config.yaml)
config.yaml    toy-baseline hyperparameters (128-d / 4 layers) — **not** the main experiment
config-1b.yaml main 1B run hyperparameters — ⚠️ still the **old** shape (1,031,906,816 / d1536 /
               32 layers); the configuration measured on 002 is 1.171B / d2048 / 23 layers
               (`docs/gpu-training/1B-预训练.md` §0.1). Read by `ops/train/_train_1b_stream.py --config`
data/          corpus construction and tokenisation (splitting, cleaning, BPE, manifest)
research/      pretraining / SFT / evaluation / report generation (60+ modules)
teaching/      teaching and tool scripts (generate, rag, quantize, dashboard, mini_transformer)
ops/           dedup/ five-round gate · corpus/ builds and audits · train/ 1B trainer and staging
               scheduler · sft/ pair dedup and QA generation · eval/ ablations, KV cache, probes
docs/          reports/ · sessions/ · evidence-20261028|29/ (raw JSON, title lists)
paper/         paper.tex and tables.md          tests/  3,232 collected tests
corpus/        corpus artefacts (untracked, rebuildable from scripts)
```

## 7. Reproduction

```bash
# corpus: composition, 8-gram repetition, quality, purity + the old-corpus row (same sampler)
python ops/corpus/_audit_v20.py && python ops/dedup/_audit_old_corpus.py

# document-level exact dedup (70,500,225 documents → 0 duplicates) and the LaTeX diagnosis
python ops/dedup/_hash_one.py && python ops/dedup/_xdedup_merge2.py
python ops/dedup/_probe_add1027.py

# 1B throughput sweep, KV cache identity, Muon negatives (the last three need a GPU)
torchrun --nproc_per_node=2 ops/eval/_bench_1b_ddp.py
python ops/eval/_bench_1b_v3.py && python ops/eval/_kvcache_verify.py
python ops/train/_bench_muon_batched.py && python ops/train/_bench_muon_steps.py

# instruction data: 8,976,523 rows → 113,002 unique pairs, and the 52.4% figure
python ops/sft/_sft_dedup.py && python ops/eval/_sft_corpus_dup.py
```

These ran on training boxes: the paths inside (`/root/autodl-tmp/...`, `D:\...`) are those machines,
and every criterion lives at the top of the file that implements it.

## 8. Known gaps

| Gap | Share of v20 | Note |
|---|---:|---|
| **Books** | **0.2%** | the binding deficit; OCR is the only route, and nothing in v20 substitutes for it |
| **Chinese history / geography** | **0.00%** | a measured zero, not an estimate; the fix is Section 4 |
| Chinese literature / humanities | 2.95% | thin |
| Encyclopaedic knowledge | 1.97% | thin |
| **Code is over target** | **34.9%** | above our own 20% target; only the staged mixture can down-weight it per stage, and we have not measured what this much code costs narrative and knowledge ability |

Three items are gaps in *evidence* rather than in data: the staged recipe is implemented and free
but **unmeasured**; the 3.04× KV-cache figure is CPU-only and is not extrapolated to a batched GPU
decoder; and Muon's learning rate, momentum and Newton–Schulz steps have never been swept, with
the NS result above blocking the cheapest shortcut. A fourth is new: the anti-repetition probe
**v1 was voided** (136M / 3,000 steps / greedy — undertrained, so "the model repeats because of the
mixture" has no 1B-scale evidence yet); v2 (59M / 12,000 steps / temp 0.8) is running.

On volume, v20 is **33.03B** against the **30.02B** quota, i.e. **1.10 epochs** — enough volume,
composition is the constraint. ⚠️ The older 「1.6 epochs against a 20.6B budget / v21 = 1.46
epochs」 arithmetic was computed for the retired 20.6B budget and no longer applies. And 30.02B is
a **post-dedup** figure: near-duplicate removal cut `jihu_java` by 98.2% and `md_code` by 66.0%,
so it is not "30B that can be picked out of v20" (`docs/v21-配额与掩码-30B.md` §4).

Code is MIT. Corpora are public datasets; per-source licences are in `docs/reports/训练报告.md`
§3.2 and `docs/sessions/PROVENANCE.md`. One Q&A source (311M tokens) declares no licence and is
used for research only, never redistributed. Training data itself is not tracked.
