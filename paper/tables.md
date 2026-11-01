> ⚠️ **本文件是表格素材草稿，以 paper/paper.tex 为准。**
> 数字口径（卷 × 解码 × 汇总）见 docs/_docs-align-20261101.md；
> 2026-11-01 更新：最佳臂为 arm11（新卷299题 19.7%），1B 配置 1.171B，
> 语料为去重后配平的 30B。

## Table 1 — Corpora

| Corpus | Domains | Characters | `corpus_version` | Documents |
|---|---|---:|---|---:|
| `wiki-330m` | 1 (encyclopaedic) | 330,001,322 | `3b93269852cf` | — |
| `md-mix` | 8, 12.5% each | 320,935,452 | `361db26e9943` | 80,761 |

`md-mix` domains: book / code / finance / gov / law / news / paper / wiki.
Character-balanced, **not** document-balanced: the same 40M characters are
301 `finance` documents and 15,198 `law` documents.

---

## Table 2 — Tokenizers: granularity and repetition

| Tokenizer | Vocab | bytes/token (wiki) | bytes/token (md-mix) | corpus tokens (wiki) | epochs @2B |
|---|---:|---:|---:|---:|---:|
| `byte` | 257 | 1.00 | 1.00 | 840,308,359 | 2.38 |
| `char` | 23,316 | 2.91 | 2.94 | 330,337,950 | 6.05 |
| `bpe-4000` | 4,000 | 3.03 | 3.48 | 285,489,243 | 7.01 |
| `bpe-8000` | 8,000 | 3.43 | 4.02 | 252,790,961 | 7.91 |
| `bpe-16000` | 16,000 | 3.76 | 4.53 | 229,096,344 | 8.73 |
| `bpe-32000` | 32,000 | 4.07 | 5.06 | 210,426,807 | 9.50 |

> The **finest tokenizer gets the fewest epochs** (byte 2.38 vs bpe-32000 9.50),
> so repetition count is correlated with granularity — pointing the opposite way
> from the granularity axis. This is a confound the equal-token protocol creates;
> the overfit diagnostic is its guard.

---

## Table 3 — Bits per byte at the end of training (S tier)

| Tokenizer | wiki-330m (n=20) | md-mix (n=6) | Δ |
|---|---:|---:|---:|
| `bpe-32000` | 1.9054 ± 0.0088 | 1.9794 ± 0.0270 | +0.0739 |
| `bpe-16000` | 1.9073 ± 0.0275 | 1.9377 ± 0.0272 | +0.0303 |
| `bpe-8000` | 1.9290 ± 0.0198 | 2.0236 ± 0.0728 | +0.0946 |
| `char` | 1.9523 ± 0.0224 | 2.1337 ± 0.0180 | +0.1814 |
| `bpe-4000` | 2.0058 ± 0.0348 | 2.1594 ± 0.0401 | +0.1537 |
| `byte` | 2.1933 ± 0.0321 | 2.3063 ± 0.0369 | +0.1130 |

> S tier: 10.6M non-embedding parameters, 164M tokens; every tokenizer is
> still learning when training stops (LR-normalised convergence ratio 0.42–0.87).
> **None of these is a paper number.**

---

## Table 4 — Which BPB differences are separable (wiki-330m, n=20)

| Pair | Δ | SE | t | verdict |
|---|---:|---:|---:|---|
| `bpe-32000` vs `byte` | -0.2878 | 0.0074 | 38.64 | separated |
| `bpe-8000` vs `byte` | -0.2642 | 0.0084 | 31.30 | separated |
| `bpe-16000` vs `byte` | -0.2859 | 0.0095 | 30.21 | separated |
| `byte` vs `char` | +0.2409 | 0.0088 | 27.50 | separated |
| `bpe-4000` vs `byte` | -0.1875 | 0.0106 | 17.70 | separated |
| `bpe-32000` vs `bpe-4000` | -0.1003 | 0.0080 | 12.50 | separated |
| `bpe-16000` vs `bpe-4000` | -0.0984 | 0.0099 | 9.92 | separated |
| `bpe-32000` vs `char` | -0.0469 | 0.0054 | 8.71 | separated |
| `bpe-4000` vs `bpe-8000` | +0.0767 | 0.0090 | 8.57 | separated |
| `bpe-4000` vs `char` | +0.0534 | 0.0093 | 5.77 | separated |
| `bpe-16000` vs `char` | -0.0450 | 0.0079 | 5.67 | separated |
| `bpe-32000` vs `bpe-8000` | -0.0236 | 0.0048 | 4.87 | separated |
| `bpe-8000` vs `char` | -0.0233 | 0.0067 | 3.49 | separated |
| `bpe-16000` vs `bpe-8000` | -0.0217 | 0.0076 | 2.86 | **tied** |
| `bpe-16000` vs `bpe-32000` | +0.0019 | 0.0065 | 0.30 | **tied** |

---

## Table 5 — ρ between the BPB ranking and the compositional ranking

Three defensible accounting conventions, reported because they disagree.

⚠️ These are the **generated** values. An earlier revision of the prose docs
quoted `+0.886 / +0.486 / −0.600` for wiki `rare_free`; no result file in this
repository produces those numbers. The prose was wrong, not the table.

**wiki-330m** (n=20 per tokenizer)

| Probe | raw gap | minus density artefact | divided by BPB |
|---|---:|---:|---:|
| 稀有−常见（自由组合） | +0.657 | +0.543 | -0.371 |
| 稀有−常见（固定搭配） | +1.000 | +0.200 | +0.143 |

**md-mix** (n=6 per tokenizer)

| Probe | raw gap | minus density artefact | divided by BPB |
|---|---:|---:|---:|
| 稀有−常见（自由组合） | +0.714 | +0.257 | -0.371 |
| 稀有−常见（固定搭配） | +0.600 | +0.257 | -0.771 |

---

## Table 6 — Matched-BPB comparison: ρ of the gap against **granularity**

All six tokenizers interpolated to the same overall BPB, so language-modelling
quality is held fixed and only granularity varies.

**wiki-330m** — n=17 per tokenizer, common BPB range [2.2665, 2.6174], target 2.4420

| Probe | ρ(raw, granularity) | ρ(density-corrected, granularity) |
|---|---:|---:|
| rare_free_minus_common_free | -0.314 | -0.943 |
| rare_bound_minus_common_bound | +0.371 | -0.429 |

**md-mix** — n=6 per tokenizer, common BPB range [2.3505, 2.7093], target 2.5299

| Probe | ρ(raw, granularity) | ρ(density-corrected, granularity) |
|---|---:|---:|
| rare_free_minus_common_free | -0.429 | -0.429 |
| rare_bound_minus_common_bound | -0.257 | -0.429 |

---

## Table 7 — The byte-density artefact as a share of the measured gap

| Corpus | Tokenizer | rare_free | rare_bound |
|---|---|---:|---:|
| wiki-330m | `byte` | 0.0% | 0.0% |
| wiki-330m | `char` | 16.0% | 1.8% |
| wiki-330m | `bpe-4000` | 125.4% | 195.1% |
| wiki-330m | `bpe-8000` | 121.8% | 172.4% |
| wiki-330m | `bpe-16000` | 121.1% | 152.6% |
| wiki-330m | `bpe-32000` | 132.4% | 132.0% |
| md-mix | `byte` | 0.0% | 0.0% |
| md-mix | `char` | 11.1% | 11.9% |
| md-mix | `bpe-4000` | 169.3% | 173.3% |
| md-mix | `bpe-8000` | 159.4% | 164.4% |
| md-mix | `bpe-16000` | 152.6% | 150.3% |
| md-mix | `bpe-32000` | 150.3% | 144.8% |

> For BPE the artefact is **larger than the effect being measured**. `byte` is
> exactly 0 by construction (one token = one byte). `char` is small but
> *opposite in sign* to the BPE family, which is why the artefact does not simply
> inflate every gap. The main table reports the density-corrected convention for
> exactly this reason — see Table 11 for why that convention is the one that
> survives resampling.

---

## Table 8 — Null-hypothesis control: is there a systematic zero point?

| Corpus | Single pairing | Mean over 8 pairings | SE | t vs 0 | Verdict |
|---|---:|---:|---:|---:|---|
| wiki-330m | -0.0320 | -0.0154 | 0.0195 | 0.79 | indistinguishable from 0 |
| md-mix | -0.1770 | +0.0030 | 0.0607 | 0.05 | indistinguishable from 0 |

> Both corpora are indistinguishable from zero. The single-pairing values
> (−0.035 and −0.180) were **realizations of a zero-mean, high-variance quantity**,
> not biases. Anyone quoting one of them as a correction is correcting noise
> with noise.

---

## Table 9 — Window-sampling variance of the crossed probe groups

| Corpus | Probe | σ across grids | smallest rank gap | σ / gap | rank ρ vs mean |
|---|---|---:|---:|---:|---|
| wiki-330m | 稀有−常见（自由组合） | 0.0442 | 0.0048 | 9.3× | 0.829 – 1.000 |
| wiki-330m | 稀有−常见（固定搭配） | 0.0499 | 0.0033 | 15.3× | 0.829 – 1.000 |
| md-mix | 稀有−常见（自由组合） | 0.0389 | 0.0100 | 3.9× | 0.943 – 1.000 |
| md-mix | 稀有−常见（固定搭配） | 0.0202 | 0.0264 | 0.8× | 1.000 – 1.000 |

---

## Table 10 — Separability with **both** variance sources combined

SE² = SE²_seed + SE²_grid. Reporting only the seed term (as the tokenizer-
comparison literature does) understates the error bar.

**wiki-330m**

| Probe | separated | window share of variance (median – max) | worst underestimate |
|---|---:|---|---:|
| 稀有−常见（自由组合） | **10/15** | 94% – 98% | 6.7× |
| 稀有−常见（固定搭配） | **10/15** | 84% – 92% | 3.6× |

**md-mix**

| Probe | separated | window share of variance (median – max) | worst underestimate |
|---|---:|---|---:|
| 稀有−常见（自由组合） | **13/15** | 29% – 65% | 1.7× |
| 稀有−常见（固定搭配） | **15/15** | 37% – 68% | 1.8× |

---

## Table 11 — Does quadrupling the probe budget help?

| Corpus | Probe | separated n=32 | separated n=128 | SE ratio (obs) | SE ratio (if independent) | effective sample gain |
|---|---|---:|---:|---:|---:|---:|
| wiki-330m | free | 10/15 | 11/15 | 0.766 | 0.500 | **1.70×** |
| wiki-330m | bound | 10/15 | 9/15 | 0.746 | 0.500 | **1.79×** |
| md-mix | free | 13/15 | 14/15 | 0.573 | 0.500 | **3.05×** |
| md-mix | bound | 15/15 | 15/15 | 0.626 | 0.500 | **2.55×** |

> If the windows inside a group were independent samples, quadrupling the
> budget would cut the standard error to 0.50×. It does not: the extreme windows
> cluster in the same rare-character regions, so extra windows re-average the same
> text structures.

---

## Table 12 — L tier: does the S-tier ordering survive 8× the compute?

`wiki-330m`, 6 tokenizers × 5 seeds, 2.0B tokens each, 110.4M total parameters (85.1M non-embedding, 6.0 tokens/parameter). Same protocol, same corpus, same probe suite as the S tier — only the scale changes.

| L rank | Tokenizer | BPB (L, n=5) | BPB (S, n=20) | Δ (L−S) | bytes/token |
|---:|---|---:|---:|---:|---:|
| 1 | `char` | 1.4060 ± 0.0336 | 1.9523 ± 0.0224 | -0.5464 | 2.90 |
| 2 | `bpe-32000` | 1.4215 ± 0.0139 | 1.9054 ± 0.0088 | -0.4839 | 4.09 |
| 3 | `bpe-16000` | 1.4339 ± 0.0552 | 1.9073 ± 0.0275 | -0.4735 | 3.77 |
| 4 | `bpe-4000` | 1.4851 ± 0.0798 | 2.0058 ± 0.0348 | -0.5207 | 3.05 |
| 5 | `bpe-8000` | 1.5259 ± 0.1774 | 1.9290 ± 0.0198 | -0.4031 | 3.44 |
| 6 | `byte` | 1.6429 ± 0.2516 | 2.1933 ± 0.0321 | -0.5504 | 1.00 |

Spearman ρ over the 6 shared tokenizers: **0.543**; identical order: **no**.
S order: `bpe-32000` > `bpe-16000` > `bpe-8000` > `char` > `bpe-4000` > `byte`.
L order: `char` > `bpe-32000` > `bpe-16000` > `bpe-4000` > `bpe-8000` > `byte`.

BPB pairwise separability at L: **0/15** pairs at t ≥ 3.0 (±0 undecidable).

| Pair | Δ | t |
|---|---:|---:|
| `byte` vs `char` | +0.2369 | 2.09 |
| `bpe-4000` vs `char` | +0.0791 | 2.04 |
| `bpe-32000` vs `byte` | -0.2214 | 1.96 |
| `bpe-16000` vs `byte` | -0.2090 | 1.81 |
| `bpe-32000` vs `bpe-4000` | -0.0636 | 1.75 |
| `bpe-8000` vs `char` | +0.1199 | 1.49 |
| `bpe-4000` vs `byte` | -0.1578 | 1.34 |
| `bpe-32000` vs `bpe-8000` | -0.1044 | 1.31 |

> ⚠️ The L error bars are **seed-only** (n=5): the window term that the S-tier Table 10 adds is not available as a separate arm here, because each L run already averaged 4 window grids internally. L separability is therefore computed on a **narrower** error bar than S — read it as an upper bound on resolution, never as a stronger claim.

> ⚠️ **The window-corrected counterpart of this count is not available at n=5.** `research/results/pilot-l-evalwindows.json` re-evaluates **6 checkpoints (one per variant, i.e. seed 0)** on 8 independent window grids, and the correction in Table 15 combines that window term with the *3-seed* arm — so its "3/15 → 2/15" is a statement about the n=3 arm, not about this table. Extending it to the full arm means re-running `research.eval_windows` over the remaining checkpoints and the tokenized corpus, i.e. machine time; until then the number above has **no** window-corrected version.

> The verdict above is also convention-dependent in exactly one direction. Re-labelling the same 15 pairs on `best_val_bpb` (the minimum over the 10 evaluation points) gives 1/15 instead of 0/15 — but that σ is smaller by construction, because a minimum over 10 noisy readings is a *selection*; and trimming the runs whose gap `末点 − best` exceeds the pre-registered 0.05 BPB raises the count to 5/15 (7/15 on `best_val_bpb`). Both versions, and the divergence rate they act on (8 of 30 runs, 26.7%), are reported in `research/results/pilot-l-two-keys.md`; neither is folded into the numbers here.

---

## Table 13 — ρ between the BPB ranking and the compositional ranking, at L

Same three accounting conventions as Table 5, computed on the L tier.

n=5 per tokenizer

| Probe | raw gap | minus density artefact | divided by BPB |
|---|---:|---:|---:|
| 稀有−常见（自由组合） | +0.371 | +0.086 | -0.371 |
| 稀有−常见（固定搭配） | +0.771 | -0.086 | -0.771 |

---

## Table 14 — Modern baselines under the equal-compute protocol (S tier, wiki-330m)

Same protocol as Tables 2/3 (10.6M non-embedding parameters, 164M tokens, `vocab_pad` 32,000, 3 seeds); only the tokenizer set differs. `entropybpe-16000` shares `bpe-16000`'s vocabulary budget on purpose, so the only difference between those two rows is **whether the boundaries are chosen by entropy**.

| Tokenizer | vocab (real / model) | B/token (probe) | B/token (corpus) | BPB (S, n=3) | train BPB | BPB if in the main arm |
|---|---|---:|---:|---:|---:|---:|
| `bpe-16000` | 16,000 / 32,000 | 3.75 | 3.668 | 1.9010 ± 0.0095 | 1.9355 | 1.9073 |
| `entropybpe-16000` | 16,000 / 32,000 | 3.35 | 3.148 | 1.9603 ± 0.0125 | 1.9189 | not in the main arm |
| `char` | 23,316 / 32,000 | 2.91 | 2.544 | 1.9640 ± 0.0056 | 1.9908 | 1.9523 |
| `subchar` | 26,133 / 32,000 | 1.04 | 1.052 | 2.4667 ± 0.3559 | 2.4452 | not in the main arm |

Two readings the table alone does not give:

- `char`: **1.9640** here vs **1.9523** in the main S arm (Δ = +0.0117) — a different batch of runs under the same protocol. That agreement is the evidence that the whole chain (tokenize → cache → load → equal-compute training → probe eval) reproduces.
- `bpe-16000`: **1.9010** here vs **1.9073** in the main S arm (Δ = -0.0063) — a different batch of runs under the same protocol. That agreement is the evidence that the whole chain (tokenize → cache → load → equal-compute training → probe eval) reproduces.

> ⚠️ `vocab` is **real / model-side**. Every arm is padded to 32,000 on the model side, so the model-side number is the experimental condition and the real number is the descriptive one (it sets how much text a fixed token budget covers). Reporting only one of them makes `subchar` look like it has twice `char`'s vocabulary.
>
> ⚠️ `subchar` pays a **disclosed** price: at ~1.05 B/token it sees about 1/2.4 of the text `char` sees under the same token budget — the same kind of trade as `byte`'s 1 token/byte, not a defect.
>
> ⚠️ The `--pilot` verdict that `research.aggregate` prints on this file is **not a verdict**: ρ there is computed over 4 tokenizers.

---

## Table 15 — L tier: which BPB distinctions survive their own evaluation noise?

`python -m research.eval_windows`: the same six checkpoints re-evaluated on 8 independent window grids of 64 windows at the same *text* positions. The reported BPB uses one fixed grid, so this term is inside every comparison and outside every error bar the results file reports.

Window grids: 8 × 64 windows × seq_len 1024, seed 0.

| Variant | BPB in the results | mean over grids | SD across grids |
|---|---:|---:|---:|
| `bpe-16000` | 1.4647 | 1.4864 | 0.0280 |
| `bpe-32000` | 1.4201 | 1.4017 | 0.0186 |
| `bpe-4000` | 1.6066 | 1.6451 | 0.0146 |
| `bpe-8000` | 1.7929 | 1.8194 | 0.0272 |
| `byte` | 1.5660 | 1.5861 | 0.0155 |
| `char` | 1.4273 | 1.4117 | 0.0284 |

Pairs: **15**. Clearing |t| ≥ 3.0: **3** on seed-only error bars, **2** once the window term is added. Inflation 1.00–2.19× (median 1.04×).

> ⚠️ **This table belongs to the n=3 arm and cannot be carried over to n=5.** The artifact was produced from **6 checkpoints — one per variant, seed 0** — and its paired window term is combined above with the *3-seed* main arm. The seed-hardened arm (`pilot-l-s2`, seeds 3/4) therefore has **no** window-corrected count at all: producing one needs `research.eval_windows` re-run over the remaining checkpoints plus the tokenized corpus, i.e. the training machine. For the n=5 verdicts in Table 12 the window term is **missing, not zero** — which is why those are quoted on seed-only bars and labelled an upper bound on resolution.

| Pair | Δ | t (seed only) | t (seed ⊕ window) | inflation |
|---|---:|---:|---:|---:|
| `byte` vs `char` | +0.1299 | 5.30 | **3.20** | 1.65× |
| `bpe-32000` vs `byte` | -0.1063 | -4.73 | **-3.07** | 1.54× |
| `bpe-16000` vs `byte` | -0.1080 | -3.18 | **-2.37** | 1.34× |
| `bpe-4000` vs `char` | +0.0776 | 1.17 | **1.05** | 1.12× |
| `bpe-32000` vs `bpe-4000` | -0.0540 | -0.83 | **-0.80** | 1.03× |
| `bpe-8000` vs `char` | +0.1119 | 0.79 | **0.77** | 1.03× |
| `bpe-16000` vs `bpe-4000` | -0.0557 | -0.79 | **-0.76** | 1.04× |
| `bpe-4000` vs `byte` | -0.0523 | -0.77 | **-0.74** | 1.04× |
| `bpe-16000` vs `bpe-8000` | -0.0900 | -0.63 | **-0.63** | 1.00× |
| `bpe-32000` vs `bpe-8000` | -0.0883 | -0.63 | **-0.62** | 1.01× |
| `bpe-32000` vs `char` | +0.0236 | 1.34 | **0.61** | 2.19× |
| `bpe-16000` vs `char` | +0.0219 | 0.71 | **0.45** | 1.58× |
| `bpe-4000` vs `bpe-8000` | -0.0343 | -0.22 | **-0.22** | 1.01× |
| `bpe-8000` vs `byte` | -0.0180 | -0.13 | **-0.12** | 1.02× |
| `bpe-16000` vs `bpe-32000` | -0.0017 | -0.06 | **-0.05** | 1.16× |

> ⚠️ The correction is **pair-dependent**, not a constant: it is largest where one of the two variants has a small seed SD (`byte`, `char`, `bpe-32000`) and negligible where seed variance already dominates. A single 'typical' inflation factor would be wrong for both ends.

---

## Table 16 — Cross-domain granularity: the ranking holds, the spacings do not

`measure_fertility.py`: the *same* tokenizer artifacts re-encoded over three text columns. Bytes per token; larger = coarser. The pipeline columns are the built corpora; the `_raw` columns are the un-normalised uploads.

| Tokenizer (vocab) | wiki | notes | code | notes_raw | code_raw |
|---|---:|---:|---:|---:|---:|
| `bpe-32000` (32,000) | 3.9934 | 2.9504 | 1.8810 | 2.6896 | 1.6603 |
| `bpe-16000` (16,000) | 3.6679 | 2.7196 | 1.7259 | 2.5078 | 1.5609 |
| `bpe-8000` (8,000) | 3.3241 | 2.4756 | 1.5771 | 2.3065 | 1.4552 |
| `entropybpe-16000` (16,000) | 3.1478 | 2.3037 | 1.4589 | 2.1458 | 1.3477 |
| `bpe-4000` (4,000) | 2.9434 | 2.2057 | 1.4401 | 2.0827 | 1.3591 |
| `char` (23,316) | 2.5438 | 1.8385 | 1.0596 | 1.7570 | 1.0523 |
| `subchar` (26,133) | 1.0517 | ✗ | ✗ | ✗ | ✗ |
| `byte` (257) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

`subchar`'s vocabulary is a **closed character set**, so it cannot encode text it has not seen: the `notes` and `code` columns raise `KeyError: 字符 '∣' 不在词表里` (8 distinct characters / 146 occurrences). Its proxy column, skipping OOV documents one by one, gives notes **1.0412** / code **1.0068** — i.e. ≈ `char`, because on ASCII-heavy code its "fineness" disappears. `char` degrades the same text silently (146 `<unk>`, 0.06% of bytes).

**Adjacent-rank spacings (relative), per column:**

| Pair | wiki | notes | code | notes_raw | code_raw |
|---|---:|---:|---:|---:|---:|
| `bpe-32000` > `bpe-16000` | 8.9% | 8.5% | 9.0% | 7.2% | 6.4% |
| `bpe-16000` > `bpe-8000` | 10.3% | 9.9% | 9.4% | 8.7% | 7.3% |
| `bpe-8000` > `entropybpe-16000` | 5.6% | 7.5% | 8.1% | 7.5% | 8.0% |
| `entropybpe-16000` > `bpe-4000` | 6.9% | 4.4% | 1.3% | 3.0% | -0.8% |
| `bpe-4000` > `char` | 15.7% | 20.0% | 35.9% | 18.5% | 29.1% |

**The quantities that actually move across domains:**

| Quantity | wiki | notes | code | notes_raw | code_raw |
|---|---:|---:|---:|---:|---:|
| BPE (`bpe-32000`) ÷ `char` | 1.570 | 1.605 | 1.775 | 1.531 | 1.578 |
| `bpe-4000` → `bpe-32000` gain | 35.7% | 33.8% | 30.6% | 29.1% | 22.2% |

Ranking by bytes/token: `bpe-32000` > `bpe-16000` > `bpe-8000` > `entropybpe-16000` > `bpe-4000` > `char` > `subchar` > `byte`.

Rank identity between columns, counting only the tokenizers both columns have:

- `wiki` vs `notes`: 7 shared → **identical**
- `wiki` vs `code`: 7 shared → **identical**
- `wiki` vs `notes_raw`: 7 shared → **identical**
- `wiki` vs `code_raw`: 7 shared → **★ DIFFERENT** ⚠️

> ⚠️ **The expected reversal did not happen.** The ranking is identical on every comparable column, so "the ordering flips when you change the domain" must **not** be written into the paper. What changes is the spacing.
>
> ⚠️ **Pending re-test.** The one exception is the *un-normalised* `code_raw` column, where `entropybpe-16000` and `bpe-4000` swap. That column is exactly the one `normalize()` was eating indentation from, so the swap is most likely an artifact of the normaliser rather than a property of the code domain. Re-measure it with the fixed `normalize()` before treating it as a finding.

---

## Table 17 — The post-training panel, and why `mc_acc` on DPO is not evidence

`python -m research.posttrain_mc table`. Four stages, **evaluation only — no retraining**. `old` is the pre-fix metric set (no length normalisation); `new` adds `mc_acc` / `mc_rank` / `mc_mrr` on the same 100 held-out items.

| Stage | `format_instruct` | `cloze_exact_instruct` | `repeated_instruct` | `repeated_raw` | `val_bpb` | `mc_acc` | `mc_rank` | `mc_mrr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 0.0100 | 0.0000 | 0.4700 | 0.5000 | 1.4099 | 0.7900 | 1.3100 | 0.8808 |
| `cpt` | 0.0100 | 0.0000 | 0.5600 | 0.6700 | 1.6040 | 0.7400 | 1.3500 | 0.8567 |
| `sft` | 0.5600 | 0.0000 | 0.7300 | 0.7700 | 2.0128 | 0.7500 | 1.3300 | 0.8642 |
| `dpo` | 0.1600 | 0.0000 | 0.5000 | 0.5900 | 2.7948 | 0.9200 | 1.1000 | 0.9575 |

The pre-fix metrics are **bit-identical** between the two panels (max |Δ| = 0.0e+00, comparable = True). `val_bpb` for `base` is `1.409889962552841` in both, and since `val_bpb` is computed straight from the validation token stream, that proves **both panels read an identical token stream** — consistent with the claim that the corpus pipeline change did not perturb evaluation, though the direct evidence for "prose is unaffected" is the byte-level +0.00% measurement.

| Pair | Δacc | p | significant at 0.05 |
|---|---:|---:|:---:|
| base-cpt | -5pt | 0.2673 | no |
| base-sft | -4pt | 0.2888 | no |
| base-dpo | +13pt | 0.0059 | **yes** |
| cpt-sft | +1pt | 1.0000 | no |
| cpt-dpo | +18pt | 0.0009 | **yes** |
| sft-dpo | +17pt | 0.0005 | **yes** |

Contamination scan — the probe text searched for **verbatim** in every training stream (a measurement, not a declaration):

| Stream | 60-char needle | 24-char needle |
|---|---:|---:|
| wiki val（题面应出自这里） | 100/100 | 100/100 |
| wiki train（预训练） | 4/100 | 4/100 |
| wiki train 前 2M token（SFT/DPO 偏好对来源） | 0/100 | 0/100 |
| md-mix train（CPT 语料） | 3/100 | 4/100 |

Dropping the 7 strict-match items leaves 93; the ordering does not change (`dpo` > `base` > `sft` > `cpt`).

> ⚠️ **`dpo`'s `mc_acc` is contaminated.** `to_dpo()` builds preference pairs as `chosen = the true answer / rejected = another sample's true answer / similar length, tolerance 3`, and `to_multiple_choice()` builds distractors with **the same recipe** (tolerance 4×n pool). So part of DPO's `mc_acc` measures the objective it was trained on, not independent knowledge.
>
> ⚠️ **Therefore "CPT buys knowledge" still has no supporting evidence.** base / CPT / SFT were never trained on that recipe and are the clean control; pairwise paired McNemar between them is significant **nowhere**. Do not report a CPT gain.
>
> ⚠️ `cloze_exact` is **0.00 on all four stages** — a floor effect from a metric that is too strict, not four models scoring zero.

---

## Table 18 — The notes probe: a second ruler, built and audited but not yet validated

`python -m research.notes_probe build`. Built from the author's own study notes, with the one property that matters: **no probe text has ever entered any training corpus.** The gold answers for code items come from **actually executing** the code, not from copying the comment beside it.

| Family | Items | Mean prompt (chars) | Mean answer (chars) | Source notes | Verified |
|---|---:|---:|---:|---:|---:|
| `cloze_acronym` | 59 | 47.5 | 3.4 | 11 | 59/59 |
| `cloze_latin` | 24 | 52.3 | 5.4 | 9 | 24/24 |
| `cloze_number` | 55 | 53.1 | 3.7 | 10 | 55/55 |
| `cloze_quote` | 62 | 50.1 | 6.4 | 8 | 62/62 |
| `code_expr` | 43 | 172.0 | 11.4 | 1 | 43/43 |
| `code_fill` | 113 | 986.2 | 37.0 | 4 | 5/113 |
| `code_run` | 23 | 240.8 | 15.0 | 1 | 23/23 |

**379** raw items and **232** finished multiple-choice items. Code items are **179 of 379 = 47.2%** — this project's corpora previously contained **0%** code. `audit_items` reports **0 violations** across 379 items.
Equal-length distractors: **97.7%** of the finished cloze multiple-choice items are exactly equal length.
Fill-in tiers: tier 0 = 64, tier 1 = 136 (tier 0 carries a delimiter or cue word; tier 1 is closed-form only).

> ⚠️ **It has never been run through the four stages**, so "it has resolution" is a construction-level argument only. On a toy model (1.05M parameters, byte vocabulary, `block_size` 128, CPU) the first 40 `cloze_mc` items score `mc_acc` 0.375 against a 0.25 chance rate and the first 25 `code_expr_mc` items 0.240. **That demonstrates the plumbing works; it is not evidence of resolution.**
>
> ⚠️ Six further weaknesses travel with this table, and none of them is minor: (1) generative fill-in may still be on the floor — "tier 1 = 136/200" means the continuation is constrained, not that a 110M model emits it verbatim; (2) quoted-string answers (62 items) are not strictly unique, so verbatim scoring would mark a paraphrase wrong (the MC form is unaffected); (3) every `code_run`/`code_expr` item comes from the *same* Python note — of 523 code blocks only ~23–43 can run locally, produce a deterministic output and not carry the answer in the source; (4) `code_fill`'s load-bearing verification covers only **5/113 = 4.4%**, so "is this line uniquely inferable?" has no mechanical evidence for the rest; (5) the plan hoped the probe would catch the note being wrong — it did not (32/32 note claims agree with execution), so "gold must come from execution" cannot be quoted as a validated necessity on this corpus; (6) code prompts are hundreds of characters long, so feeding them straight to the unmodified `PT.mc_accuracy` raises `AssertionError: input exceeds block_size` (reproduced at `block_size=128`) — use `NP.score_mc_items`, which left-truncates internally.

---

## Table 19 — Generation quality is a second axis, and it is not collinear with BPB

576 generations on validation-set fragments (48 prompts × 6 variants × 2 decoding modes), 96 tokens each, temperature 0.8, top-k 200, top-p 0.95, repeat penalty 1.15, seed 0. Machine: cpu, torch 2.11.0+cpu, 16 workers × 1 threads on 16 logical cores. Equal-byte control: every length-sensitive quantity is recomputed after truncating each output to 96 B (`@b96`).

**Mode `sample`**

| Axis (better) | `bpe-16000` | `bpe-32000` | `bpe-4000` | `bpe-8000` | `byte` | `char` |
|---|---:|---:|---:|---:|---:|---:|
| 有效字数（去 U+FFFD） (high) | 134.646 ± 20.642 | 143.854 ± 27.717 | 109.458 ± 15.983 | 123.042 ± 17.444 | 34.875 ± 4.149 | 96.000 ± 0.000 |
| 汉字数 (high) | 105.271 ± 18.494 | 112.583 ± 29.569 | 87.292 ± 17.270 | 88.771 ± 23.264 | 26.021 ± 3.091 | 78.167 ± 10.812 |
| 等字节口径汉字数 (high) | 26.438 ± 3.038 | 27.208 ± 3.957 | 26.896 ± 2.363 | 25.104 ± 4.990 | 26.021 ± 3.091 | 27.292 ± 2.775 |
| 再去掉末尾重复块后的字数 (high) | 134.646 ± 20.642 | 143.854 ± 27.717 | 109.458 ± 15.983 | 123.042 ± 17.444 | 34.875 ± 4.149 | 96.000 ± 0.000 |
| 3-gram 重复率 (low) | 0.067 ± 0.054 | 0.073 ± 0.145 | 0.077 ± 0.087 | 0.055 ± 0.069 | 0.020 ± 0.056 | 0.064 ± 0.116 |
| 标点循环占输出比例（尺度无关） (low) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 等字节口径标点循环字符数 (low) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| token 空间最长循环（粒度无关） (low) | 0.062 ± 0.433 | 0.792 ± 5.485 | 0.229 ± 1.588 | 0.542 ± 1.383 | 0.062 ± 0.433 | 0.604 ± 2.973 |
| 句末标点密度（等字节） (high) | 0.023 ± 0.017 | 0.021 ± 0.017 | 0.022 ± 0.018 | 0.017 ± 0.017 | 0.022 ± 0.020 | 0.025 ± 0.022 |
| 标点/汉字比 (low) | 0.141 ± 0.060 | 0.225 ± 0.512 | 0.152 ± 0.083 | 0.175 ± 0.094 | 0.172 ± 0.113 | 0.137 ± 0.077 |
| 跨提示词雷同度 (low) | 0.006 ± 0.007 | 0.004 ± 0.006 | 0.005 ± 0.007 | 0.006 ± 0.006 | 0.005 ± 0.006 | 0.006 ± 0.006 |

**Mode `greedy`**

| Axis (better) | `bpe-16000` | `bpe-32000` | `bpe-4000` | `bpe-8000` | `byte` | `char` |
|---|---:|---:|---:|---:|---:|---:|
| 有效字数（去 U+FFFD） (high) | 130.792 ± 24.871 | 139.792 ± 29.717 | 112.208 ± 35.563 | 114.479 ± 20.019 | 35.875 ± 9.321 | 96.000 ± 0.000 |
| 汉字数 (high) | 92.688 ± 32.524 | 105.312 ± 35.876 | 84.833 ± 20.262 | 75.854 ± 25.624 | 26.646 ± 4.555 | 73.271 ± 15.482 |
| 等字节口径汉字数 (high) | 24.812 ± 5.193 | 25.521 ± 4.429 | 26.521 ± 2.379 | 23.396 ± 5.014 | 26.646 ± 4.555 | 26.229 ± 4.353 |
| 再去掉末尾重复块后的字数 (high) | 119.583 ± 40.868 | 122.062 ± 49.976 | 95.271 ± 50.714 | 110.396 ± 28.622 | 30.354 ± 8.083 | 79.750 ± 31.000 |
| 3-gram 重复率 (low) | 0.574 ± 0.214 | 0.426 ± 0.268 | 0.574 ± 0.238 | 0.548 ± 0.257 | 0.211 ± 0.245 | 0.508 ± 0.232 |
| 标点循环占输出比例（尺度无关） (low) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| 等字节口径标点循环字符数 (low) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| token 空间最长循环（粒度无关） (low) | 14.833 ± 28.189 | 9.854 ± 25.015 | 16.167 ± 29.318 | 20.312 ± 29.679 | 2.062 ± 13.854 | 12.646 ± 29.404 |
| 句末标点密度（等字节） (high) | 0.021 ± 0.014 | 0.025 ± 0.014 | 0.021 ± 0.013 | 0.017 ± 0.016 | 0.019 ± 0.014 | 0.024 ± 0.014 |
| 标点/汉字比 (low) | 0.249 ± 0.242 | 0.211 ± 0.199 | 0.195 ± 0.237 | 0.328 ± 0.339 | 0.139 ± 0.140 | 0.169 ± 0.132 |
| 跨提示词雷同度 (low) | 0.007 ± 0.007 | 0.007 ± 0.007 | 0.009 ± 0.008 | 0.007 ± 0.007 | 0.008 ± 0.009 | 0.009 ± 0.007 |

**Rank correlation against BPB (ρ / flipped pairs out of 15).** All four BPB conventions are shown because they disagree with each other: endpoint vs `best_val_bpb`, and 5-seed mean vs seed 0.

| Mode | Axis | val_bpb·5seed | val_bpb·seed0 | best_val_bpb·5seed | best_val_bpb·seed0 |
|---|---|---|---|---|
| `sample` | 有效字数（去 U+FFFD） | 0.37 / 5 | 0.31 / 6 | 0.26 / 6 | 0.77 / 3 |
| `sample` | 汉字数 | 0.37 / 5 | 0.31 / 6 | 0.26 / 6 | 0.77 / 3 |
| `sample` | 等字节口径汉字数 | 0.89 / 2 | 0.77 / 3 | 0.37 / 5 | -0.14 / 8 |
| `sample` | 再去掉末尾重复块后的字数 | 0.37 / 5 | 0.31 / 6 | 0.26 / 6 | 0.77 / 3 |
| `sample` | 3-gram 重复率 | -0.49 / 10 | -0.26 / 9 | -0.03 / 7 | -0.14 / 8 |
| `sample` | 标点循环占输出比例（尺度无关） | — / 0 | — / 0 | — / 0 | — / 0 |
| `sample` | 等字节口径标点循环字符数 | — / 0 | — / 0 | — / 0 | — / 0 |
| `sample` | token 空间最长循环（粒度无关） | -0.64 / 10 | -0.46 / 9 | -0.32 / 9 | -0.12 / 8 |
| `sample` | 句末标点密度（等字节） | 0.43 / 5 | 0.43 / 4 | 0.43 / 6 | -0.14 / 9 |
| `sample` | 标点/汉字比 | 0.37 / 5 | 0.09 / 6 | 0.54 / 4 | -0.03 / 7 |
| `sample` | 跨提示词雷同度 | 0.09 / 7 | 0.54 / 4 | -0.60 / 10 | -0.60 / 11 |
| `greedy` | 有效字数（去 U+FFFD） | 0.37 / 5 | 0.31 / 6 | 0.26 / 6 | 0.77 / 3 |
| `greedy` | 汉字数 | 0.43 / 4 | 0.37 / 5 | 0.14 / 7 | 0.60 / 4 |
| `greedy` | 等字节口径汉字数 | -0.20 / 8 | 0.09 / 7 | -0.60 / 11 | -0.94 / 14 |
| `greedy` | 再去掉末尾重复块后的字数 | 0.37 / 5 | 0.31 / 6 | 0.26 / 6 | 0.77 / 3 |
| `greedy` | 3-gram 重复率 | -0.14 / 9 | 0.31 / 6 | -0.43 / 10 | -0.60 / 11 |
| `greedy` | 标点循环占输出比例（尺度无关） | — / 0 | — / 0 | — / 0 | — / 0 |
| `greedy` | 等字节口径标点循环字符数 | — / 0 | — / 0 | — / 0 | — / 0 |
| `greedy` | token 空间最长循环（粒度无关） | 0.09 / 6 | 0.66 / 3 | -0.31 / 9 | -0.49 / 10 |
| `greedy` | 句末标点密度（等字节） | 0.89 / 2 | 0.94 / 1 | 0.37 / 5 | 0.14 / 6 |
| `greedy` | 标点/汉字比 | -0.03 / 7 | 0.26 / 6 | -0.37 / 10 | -0.89 / 13 |
| `greedy` | 跨提示词雷同度 | -0.14 / 8 | 0.09 / 7 | -0.14 / 9 | 0.54 / 6 |

- BPB `val_bpb·5seed` (best → worst): `char` > `bpe-32000` > `bpe-16000` > `bpe-4000` > `bpe-8000` > `byte`
- BPB `val_bpb·seed0` (best → worst): `bpe-32000` > `char` > `bpe-16000` > `byte` > `bpe-4000` > `bpe-8000`
- BPB `best_val_bpb·5seed` (best → worst): `char` > `bpe-16000` > `bpe-8000` > `bpe-32000` > `bpe-4000` > `byte`
- BPB `best_val_bpb·seed0` (best → worst): `bpe-16000` > `bpe-8000` > `bpe-32000` > `char` > `bpe-4000` > `byte`

**Separability.** Criterion reused from `research.pilot_analysis.pairwise_significance`: three-state, `|t| ≥ 3.0`. Multiplicity correction as in `notes_probe_eval`: Bonferroni α = 0.05 / 15.

| Mode | Axis | separated (\|t\|≥3.0) | separated (Bonferroni) | undecidable | degenerate |
|---|---|---:|---:|---:|---:|
| `sample` | 有效字数（去 U+FFFD） | **13/15** | 13/15 | 0 | 0 |
| `sample` | 汉字数 | **12/15** | 12/15 | 0 | 0 |
| `sample` | 等字节口径汉字数 | **0/15** | 0/15 | 0 | 0 |
| `sample` | 再去掉末尾重复块后的字数 | **13/15** | 13/15 | 0 | 0 |
| `sample` | 3-gram 重复率 | **2/15** | 2/15 | 0 | 0 |
| `sample` | 标点循环占输出比例（尺度无关） | **0/15** | 0/15 | 15 | 15 |
| `sample` | 等字节口径标点循环字符数 | **0/15** | 0/15 | 15 | 15 |
| `sample` | token 空间最长循环（粒度无关） | **0/15** | 0/15 | 0 | 0 |
| `sample` | 句末标点密度（等字节） | **0/15** | 0/15 | 0 | 0 |
| `sample` | 标点/汉字比 | **0/15** | 0/15 | 0 | 0 |
| `sample` | 跨提示词雷同度 | **0/15** | 0/15 | 0 | 0 |
| `greedy` | 有效字数（去 U+FFFD） | **12/15** | 12/15 | 0 | 0 |
| `greedy` | 汉字数 | **10/15** | 10/15 | 0 | 0 |
| `greedy` | 等字节口径汉字数 | **2/15** | 2/15 | 0 | 0 |
| `greedy` | 再去掉末尾重复块后的字数 | **8/15** | 8/15 | 0 | 0 |
| `greedy` | 3-gram 重复率 | **6/15** | 5/15 | 0 | 0 |
| `greedy` | 标点循环占输出比例（尺度无关） | **0/15** | 0/15 | 15 | 15 |
| `greedy` | 等字节口径标点循环字符数 | **0/15** | 0/15 | 15 | 15 |
| `greedy` | token 空间最长循环（粒度无关） | **2/15** | 1/15 | 0 | 0 |
| `greedy` | 句末标点密度（等字节） | **0/15** | 0/15 | 0 | 0 |
| `greedy` | 标点/汉字比 | **2/15** | 1/15 | 0 | 0 |
| `greedy` | 跨提示词雷同度 | **0/15** | 0/15 | 0 | 0 |

> Degenerate = both groups are the same constant (`se = 0`, `Δ = 0`). `welch` returns `t = inf` there, which `|t| ≥ 3.0` would read as *separated*: zero information scored as a significant difference. Those pairs are downgraded to undecidable here and counted in their own column.

**Length artefact check.** `ρ(axis, n_chars)` near ±1 means the axis is mostly length. The equal-byte column re-ranks the same variants after truncating every output to the same byte budget, i.e. after taking away the free extra material that coarse tokenizers get at a fixed *token* budget.

| Mode | Axis | ρ(axis, chars) | equal-byte re-rank flips | raw order | equal-byte order |
|---|---|---:|---:|---|---|
| `sample` | 有效字数（去 U+FFFD） | +1.00 | 9/15 | bpe-32000 > bpe-16000 > bpe-8000 > bpe-4000 > char > byte | bpe-8000 > byte > bpe-16000 > char > bpe-32000 > bpe-4000 |
| `sample` | 汉字数 | +0.84 | 7/15 | bpe-32000 > bpe-16000 > bpe-8000 > bpe-4000 > char > byte | char > bpe-32000 > bpe-4000 > bpe-16000 > byte > bpe-8000 |
| `sample` | 等字节口径汉字数 | +0.09 | — | — | — |
| `sample` | 再去掉末尾重复块后的字数 | +1.00 | 9/15 | bpe-32000 > bpe-16000 > bpe-8000 > bpe-4000 > char > byte | bpe-8000 > byte > bpe-16000 > char > bpe-32000 > bpe-4000 |
| `sample` | 3-gram 重复率 | +0.38 | 11/15 | byte > bpe-8000 > char > bpe-16000 > bpe-32000 > bpe-4000 | bpe-16000 > bpe-4000 > bpe-32000 > bpe-8000 > byte > char |
| `sample` | 标点循环占输出比例（尺度无关） | — | — | — | — |
| `sample` | 等字节口径标点循环字符数 | — | — | — | — |
| `sample` | token 空间最长循环（粒度无关） | +0.11 | — | — | — |
| `sample` | 句末标点密度（等字节） | -0.10 | — | — | — |
| `sample` | 标点/汉字比 | -0.14 | 3/15 | char > bpe-16000 > bpe-4000 > byte > bpe-8000 > bpe-32000 | char > bpe-4000 > byte > bpe-16000 > bpe-32000 > bpe-8000 |
| `sample` | 跨提示词雷同度 | -0.08 | — | — | — |
| `greedy` | 有效字数（去 U+FFFD） | +1.00 | 8/15 | bpe-32000 > bpe-16000 > bpe-8000 > bpe-4000 > char > byte | bpe-8000 > bpe-16000 > byte > char > bpe-32000 > bpe-4000 |
| `greedy` | 汉字数 | +0.74 | 10/15 | bpe-32000 > bpe-16000 > bpe-4000 > bpe-8000 > char > byte | byte > bpe-4000 > char > bpe-32000 > bpe-16000 > bpe-8000 |
| `greedy` | 等字节口径汉字数 | -0.10 | — | — | — |
| `greedy` | 再去掉末尾重复块后的字数 | +0.82 | 4/15 | bpe-32000 > bpe-16000 > bpe-8000 > bpe-4000 > char > byte | bpe-8000 > bpe-16000 > bpe-32000 > char > bpe-4000 > byte |
| `greedy` | 3-gram 重复率 | +0.15 | 5/15 | byte > bpe-32000 > char > bpe-8000 > bpe-4000 > bpe-16000 | bpe-32000 > char > bpe-16000 > byte > bpe-8000 > bpe-4000 |
| `greedy` | 标点循环占输出比例（尺度无关） | — | — | — | — |
| `greedy` | 等字节口径标点循环字符数 | — | — | — | — |
| `greedy` | token 空间最长循环（粒度无关） | +0.05 | — | — | — |
| `greedy` | 句末标点密度（等字节） | +0.01 | — | — | — |
| `greedy` | 标点/汉字比 | +0.07 | 0/15 | byte > char > bpe-4000 > bpe-32000 > bpe-16000 > bpe-8000 | byte > char > bpe-4000 > bpe-32000 > bpe-16000 > bpe-8000 |
| `greedy` | 跨提示词雷同度 | -0.10 | — | — | — |

**Can the generation side split the pairs BPB calls tied?**

| Mode | Axis | of BPB-endpoint tied pairs: separated (Welch) | separated (per-prompt paired) |
|---|---|---:|---:|
| `sample` | 有效字数（去 U+FFFD） | 13/15 | 15/15 |
| `sample` | 汉字数 | 12/15 | 13/15 |
| `sample` | 等字节口径汉字数 | 0/15 | 1/15 |
| `sample` | 再去掉末尾重复块后的字数 | 13/15 | 15/15 |
| `sample` | 3-gram 重复率 | 2/15 | 4/15 |
| `sample` | 标点循环占输出比例（尺度无关） | 0/15 | 0/15 |
| `sample` | 等字节口径标点循环字符数 | 0/15 | 0/15 |
| `sample` | token 空间最长循环（粒度无关） | 0/15 | 0/15 |
| `sample` | 句末标点密度（等字节） | 0/15 | 1/15 |
| `sample` | 标点/汉字比 | 0/15 | 0/15 |
| `sample` | 跨提示词雷同度 | 0/15 | 4/15 |
| `greedy` | 有效字数（去 U+FFFD） | 12/15 | 14/15 |
| `greedy` | 汉字数 | 10/15 | 11/15 |
| `greedy` | 等字节口径汉字数 | 2/15 | 6/15 |
| `greedy` | 再去掉末尾重复块后的字数 | 8/15 | 10/15 |
| `greedy` | 3-gram 重复率 | 6/15 | 7/15 |
| `greedy` | 标点循环占输出比例（尺度无关） | 0/15 | 0/15 |
| `greedy` | 等字节口径标点循环字符数 | 0/15 | 0/15 |
| `greedy` | token 空间最长循环（粒度无关） | 2/15 | 3/15 |
| `greedy` | 句末标点密度（等字节） | 0/15 | 1/15 |
| `greedy` | 标点/汉字比 | 2/15 | 3/15 |
| `greedy` | 跨提示词雷同度 | 0/15 | 6/15 |

**Diversity across prompts** (pooled; descriptive only, no test):

| Variant | Mode | pooled 3-gram repeat rate | unique outputs | modal first-16 share |
|---|---|---:|---:|---:|
| `bpe-16000` | `greedy` | 0.612 | 0.958 | 0.042 |
| `bpe-16000` | `sample` | 0.159 | 0.958 | 0.042 |
| `bpe-32000` | `greedy` | 0.480 | 0.958 | 0.042 |
| `bpe-32000` | `sample` | 0.154 | 0.958 | 0.042 |
| `bpe-4000` | `greedy` | 0.633 | 0.958 | 0.042 |
| `bpe-4000` | `sample` | 0.158 | 0.958 | 0.042 |
| `bpe-8000` | `greedy` | 0.571 | 0.958 | 0.042 |
| `bpe-8000` | `sample` | 0.147 | 0.958 | 0.042 |
| `byte` | `greedy` | 0.339 | 0.958 | 0.042 |
| `byte` | `sample` | 0.093 | 0.958 | 0.042 |
| `char` | `greedy` | 0.576 | 0.958 | 0.042 |
| `char` | `sample` | 0.146 | 0.958 | 0.042 |

**Verdict (computed):**

- `sample`: 9/11 axes flip at least one pair against the BPB ranking, 6/11 disagree on the winner. Strongest axis: **有效字数（去 U+FFFD）** — 13/15 pairs separated (Bonferroni 13/15) where BPB separates 0/15 on its own seed-hardened L arm (Table 12). At most 15 of BPB's 15 tied pairs are split by any single axis.
- `greedy`: 9/11 axes flip at least one pair against the BPB ranking, 9/11 disagree on the winner. Strongest axis: **有效字数（去 U+FFFD）** — 12/15 pairs separated (Bonferroni 12/15) where BPB separates 0/15 on its own seed-hardened L arm (Table 12). At most 14 of BPB's 15 tied pairs are split by any single axis.
---

## Table 20 — K-12: the ranking survives a third domain, the spacing thins out

`measure_fertility.py`, same columns and same tokenizer artifacts as Table 16, with `corpus/k12-mix` added as a third domain. Bytes per token; larger = coarser.

| Tokenizer (vocab) | wiki | code | k12 | code_raw |
|---|---:|---:|---:|---:|
| `bpe-32000` (32,000) | 3.9934 | 1.6670 | 3.3530 | 1.6603 |
| `bpe-16000` (16,000) | 3.6679 | 1.5657 | 3.1102 | 1.5609 |
| `bpe-8000` (8,000) | 3.3241 | 1.4581 | 2.8595 | 1.4552 |
| `entropybpe-16000` (16,000) | 3.1478 | 1.3490 | 2.7725 | 1.3477 |
| `bpe-4000` (4,000) | 2.9434 | 1.3609 | 2.5627 | 1.3591 |
| `char` (23,316) | 2.5438 | 1.0479 | 2.3765 | 1.0523 |
| `subchar` (26,133) | 1.0517 | ✗ | ✗ | ✗ |
| `byte` (257) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**Adjacent-rank spacings, per column.** A pair whose gap collapses is a pair the domain could flip:

| Pair | wiki | code | k12 | code_raw |
|---|---:|---:|---:|---:|
| `bpe-32000` > `bpe-16000` | 8.9% | 6.5% | 7.8% | 6.4% |
| `bpe-16000` > `bpe-8000` | 10.3% | 7.4% | 8.8% | 7.3% |
| `bpe-8000` > `entropybpe-16000` | 5.6% | 8.1% | 3.1% | 8.0% |
| `entropybpe-16000` > `bpe-4000` | 6.9% | -0.9% | 8.2% | -0.8% |
| `bpe-4000` > `char` | 15.7% | 29.9% | 7.8% | 29.1% |
| `char` > `subchar` | 141.9% | ✗ | ✗ | ✗ |
| `subchar` > `byte` | 5.2% | ✗ | ✗ | ✗ |

Rank identity against `wiki`, counting only tokenizers both columns have:

- `wiki` vs `code`: 7 shared → **★ DIFFERENT**
- `wiki` vs `k12`: 7 shared → **identical**
- `wiki` vs `code_raw`: 7 shared → **★ DIFFERENT**

`subchar`'s vocabulary is a closed character set, so on both non-wiki columns it **cannot encode the corpus at all** (`KeyError`); its 1.05 B/token on wiki is not a granularity it can carry into a mixed domain. It also owns only 103 of 108 probed characters as a single token, versus 108 for `char` and 73 for `bpe-32000`.

**Is the column an artefact of the normaliser?** The three corpora were not built by the same `normalize()`. Pre-fix version taken live from `git show b88e9b0^:data/pipeline.py` (source sha1 `3dd92c82a477`), so this is a measurement, not a recollection:

| Source text | lines | lines the versions disagree on | token-count change (min → max over tokenizers) | B/token change |
|---|---:|---:|---|---:|
| `k12_val` | 13,748 | 0 | +0.000% → +0.000% | +0.000% → +0.000% |
| `wiki_val_pre_fix` | 5,945 | 0 | +0.000% → +0.000% | +0.000% → +0.000% |
| `code_raw` | 8,108 | 4,821 | -28.004% → -18.785% | +0.000% → +12.804% |

> ⚠️ **Reading.** `+0.000%` with `0` disagreeing lines means the version difference cannot move that column at all — K-12 textbooks carry no indentation runs, so the `k12` column is version-independent. Two caveats on the other columns: `wiki` is frozen pre-fix and cannot be recomputed (its stored text is a fixed point of **both** normalisers — the fix commit measured pure prose at +0.00%, so nothing is expected to move); the `code` column above was **rebuilt locally with the fixed normaliser**, because the machine that built the Table 16 corpora is offline — had it been built pre-fix, as Table 16's was, its B/token would differ by up to +12.8%. The `code_raw` row is the size of that confound.
---

## Table 21 — Digits and maths symbols in the mixed domain

200,000 characters of `corpus/k12-mix`. Each cell is the number of tokens that tokenizer needs for the **single character**; a bold `1` means the tokenizer owns that symbol outright.

| Char | in sample | `bpe-16000` | `bpe-32000` | `bpe-4000` | `bpe-8000` | `byte` | `char` | `entropybpe-16000` | `subchar` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `+` | 549 | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** |
| `-` | 777 | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** |
| `×` | 117 | **1** | **1** | 2 | **1** | 2 | **1** | **1** | **1** |
| `÷` | 0 | 2 | 2 | 2 | 2 | 2 | **1** | 2 | **1** |
| `=` | 150 | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** |
| `∫` | 0 | 2 | 2 | 3 | 2 | 3 | **1** | 2 | **1** |
| `π` | 0 | 2 | **1** | 2 | 2 | 2 | **1** | **1** | **1** |
| `0` | 1,162 | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** |
| `9` | 588 | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** |
| `²` | 0 | 2 | **1** | 2 | 2 | 2 | **1** | **1** | **1** |
| `≤` | 0 | 3 | 2 | 3 | 3 | 3 | **1** | 2 | **1** |
| `√` | 0 | 2 | 2 | 3 | 2 | 3 | **1** | 2 | **1** |
| `α` | 0 | **1** | **1** | 2 | **1** | 2 | **1** | **1** | **1** |
| `（` | 1,327 | **1** | **1** | **1** | **1** | 3 | **1** | **1** | 3 |
| `。` | 3,018 | **1** | **1** | **1** | **1** | 3 | **1** | **1** | **1** |
| `x` | 36 | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** |

| Tokenizer | probed characters owned as a single token (of 108) |
|---|---:|
| `bpe-16000` | 58 |
| `bpe-32000` | 73 |
| `bpe-4000` | 48 |
| `bpe-8000` | 55 |
| `byte` | 42 |
| `char` | 108 |
| `entropybpe-16000` | 72 |
| `subchar` | 103 |

**Numbers.** Below: fixed literals, then the corpus's own 8,238 digit runs.

| Literal | `bpe-16000` | `bpe-32000` | `bpe-4000` | `bpe-8000` | `byte` | `char` | `entropybpe-16000` | `subchar` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `7` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `42` | 1 | 1 | 1 | 1 | 2 | 2 | 2 | 2 |
| `365` | 2 | 1 | 2 | 2 | 3 | 3 | 3 | 3 |
| `2026` | 2 | 2 | 2 | 2 | 4 | 4 | 3 | 4 |
| `12345` | 2 | 2 | 3 | 3 | 5 | 5 | 4 | 5 |
| `987654321` | 5 | 5 | 6 | 5 | 9 | 9 | 8 | 9 |
| `1000000000` | 4 | 3 | 5 | 4 | 10 | 10 | 4 | 10 |

| Tokenizer | tokens per digit (mean) | min | max |
|---|---:|---:|---:|
| `bpe-16000` | 0.8688 | 0.2500 | 3.0000 |
| `bpe-32000` | 0.8496 | 0.2500 | 3.0000 |
| `bpe-4000` | 0.9024 | 0.2500 | 3.0000 |
| `bpe-8000` | 0.8771 | 0.2500 | 3.0000 |
| `byte` | 1.0268 | 1.0000 | 3.0000 |
| `char` | 1.0000 | 1.0000 | 1.0000 |
| `entropybpe-16000` | 1.0000 | 0.4000 | 3.0000 |
| `subchar` | 1.0020 | 1.0000 | 3.0000 |

**Expressions.** Whole formulas, not single characters — this is where the granularity ranking of Table 20 does *not* carry over (a character-level vocabulary cannot merge digits, so `char` loses ground on long literals while winning on rare symbols):

| Expression | `bpe-16000` | `bpe-32000` | `bpe-4000` | `bpe-8000` | `byte` | `char` | `entropybpe-16000` | `subchar` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `3+5=8` | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| `12÷4=3` | 6 | 6 | 6 | 6 | 7 | 6 | 7 | 6 |
| `2×3=6` | 5 | 5 | 6 | 5 | 6 | 5 | 5 | 5 |
| `1/2+1/3=5/6` | 11 | 11 | 11 | 11 | 11 | 11 | 11 | 11 |
| `x²+2x+1=0` | 10 | 9 | 10 | 10 | 10 | 9 | 9 | 9 |
| `π≈3.14` | 8 | 6 | 8 | 8 | 9 | 6 | 7 | 6 |
| `a²+b²=c²` | 11 | 8 | 11 | 11 | 11 | 8 | 8 | 8 |
| `sin30°=0.5` | 8 | 8 | 9 | 8 | 11 | 10 | 9 | 10 |
| `100%` | 2 | 2 | 2 | 2 | 4 | 4 | 3 | 4 |
| `∫₀¹x²dx` | 12 | 11 | 13 | 12 | 13 | 7 | 11 | 7 |
| `1+2+3+…+100` | 9 | 9 | 9 | 9 | 13 | 11 | 10 | 11 |
| `−3<x≤7` | 8 | 7 | 10 | 8 | 10 | 6 | 7 | 6 |
| `x∈R` | 4 | 4 | 5 | 4 | 5 | 3 | 4 | 3 |
| `√2≈1.414` | 10 | 9 | 11 | 10 | 12 | 8 | 10 | 8 |
| `5!=120` | 4 | 4 | 5 | 4 | 6 | 6 | 4 | 6 |

---

## Table 22 — Generation-side repetition: the ranking is orthogonal to val loss

Same protocol for every checkpoint: **20 fixed prompts, greedy decoding, n = 64**.
Four metrics: median output length (chars), **repeated 4-grams as a share of 4-gram
positions within one output**, `d2` (distinct-2, higher = more diverse), and the number
of outputs that terminate on EOS rather than hitting the token cap.

| Checkpoint | Architecture | val_mean | len (med) | **rep-4gram** | d2 | EOS |
|---|---|---:|---:|---:|---:|---:|
| `M500.latest` | modern + Muon | **2.081** | 51 | **83.3%** | 0.360 | 13/20 |
| `M500L.latest` | legacy + AdamW | 2.204 | 41 | **26.3%** | 0.867 | 14/20 |
| `N336.latest` | 336M | 2.2450 | 66 | **84.7%** | 0.417 | 4/8 |
| `N336S5` | 336M + SFT | — | — | **55.6%** | — | — |

**The checkpoint with the better validation loss repeats three times as much.**
`M500` improves `val_mean` by 0.123 nat over `M500L` while its repeated-4-gram share
rises from 26.3% to 83.3% and `d2` collapses from 0.867 to 0.360. A single axis
(val/loss) therefore cannot rank these two checkpoints.

`N336.latest` shows the same dissociation: repetition is worse than `M500L`
(84.7% vs 26.3%) while only 4 of 8 outputs terminate. `N336S5` shows the degeneration
returning mid-SFT-chain (55.6%) after earlier chain members had suppressed it.

---

## Table 23 — Controlled continuation on duplicated data: monotone degeneration

Start `M500L.latest`, continue for **0.5B tokens** on the **un-deduplicated** corpus
(`corpus-65k`, no dedup applied), lr 2e-5, 30,517 steps, checkpoint + evaluate every 8,000 steps.

| Step | len (med) | **rep-4gram** | d2 | EOS |
|---:|---:|---:|---:|---:|
| 0 (start) | 41 | 26.3% | 0.867 | 14/20 |
| 8,000 | 39 | 70.0% | 0.714 | 13/20 |
| 16,000 | 79 | 80.8% | 0.219 | 11/20 |
| 24,000 | 39 | 92.0% | 0.200 | 11/20 |
| 30,517 | 72 | **89.0%** | 0.142 | 11/20 |

Repetition rises **monotonically** (26.3% → 89.0%, 3.4x) while training loss falls to
3.4–3.5 over the same interval. **On this axis loss is an invalid criterion**: the run
that produces the most degenerate samples also produces the lowest loss.

Median output length moves in the *opposite* direction to quality (41 → 72 chars while
repetition triples), so length alone would report this run as an improvement.

---

## Table 24 — Corpus audit: mislabelled profiles and what survives dedup

Audit of the pretraining corpus, and of the new pipeline that replaces the duplicated
profiles. The new pipeline uses the **publisher-supplied dedup flags** (document level
`duplicate_file` / `to_inspect`; paragraph level `duplicate` / `cross_file_duplicate` /
`md5`) plus three quality gates (placeholder blacklist, Chinese-character share ≥ 30%,
body length ≥ 50 chars).

| Profile | Tokens / size | Measured | Verdict |
|---|---|---|---|
| `code` | 1.849B (12.5%) | 0 newlines, 0.2% Chinese, 3.85% brackets, 13.9 keyword hits/kchar | **Minified JS** — teaches punctuation, not structure |
| `ic2_code` | 0.062B | 68.9% Chinese | **Prose about code**, not code |
| `tool2` | 107M | 100% repeated 4-grams within documents | Template augmentation output |
| `co_ann_report` | 6.24 GB (41,449 docs) | **41,449 → 0 kept** | Every paragraph flagged duplicated |
| `math` | 115,470,993 rows | English (prm800k), 1 paragraph per row | Step-level English reasoning, low value for a Chinese model |

MNBVC cleaning result: **17,323M characters ≈ 11.2B tokens** (1.54 chars/token), 10 categories.

| Category | In | Out | Kept |
|---|---:|---:|---:|
| wiki | 10,461,356 | 9,051,593 | **86.5%** |
| news | 1,331,891 | 1,307,723 | 98.2% |
| crawler | 3,821,873 | 3,479,639 | 91.0% |
| book | 479,633 | 353,068 | 73.6% |
| patent | 177,923 | 88,221 | 49.6% |
| law | 7,171,970 | 2,640,865 | 36.8% |
| medical | 114,367 | 27,974 | 24.5% |
| forum | 2,095,333 | 32,711 | 1.6% (reader schema bug) |
| math | 115,470,993 | 0 | 0% |
| co_ann_report | 41,449 | 0 | 0% |

**Independent verification** — the publisher's flags are not trusted; paragraph-level
`blake2b` hashes are recomputed on 20,000 paragraphs drawn from both the raw and the
cleaned corpus:

| Category | Raw duplicate rate | Cleaned |
|---|---:|---:|
| blog | **10.41%** | **0.04%** |
| book | 2.40% | 0.56% |

**Template density does not improve.** Template-phrase hits per 10,000 characters,
before → after: wiki 6.9 → 7.2, news 7.6 → 7.7, book 5.0 → 7.4, blog 4.8 → 7.7;
sentence-length dispersion falls in all four. Deduplication removes *verbatim* repeats,
not *sentence patterns*; the length and Chinese-share gates additionally favour formal
written text over conversational text. The absolute level (~7 per 10k characters) is in
the normal encyclopaedic/news range (the `med` profile measures **39.8**), so the corpus
is usable — but "insufficient colloquial register" is a known limitation of this pipeline.

---

## Table 25 — The control that settles it: continuation collapses with or without a learnable step

Seven continuation runs from `M500L.latest`, all evaluated with the same protocol (20 fixed
prompts, greedy decoding, n=64). `rep4` is the fraction of 4-gram positions whose 4-gram
recurs in the output.

| Run | Condition | **rep4** | eos | d2 |
|---|---|---:|---:|---:|
| Baseline (`M500L.latest`) | no training | **26.3%** | 14/20 | 0.867 |
| **`lr = 1e-12` (weights effectively frozen)** | same corpus, same 1000 steps | **26.3%** — *byte-identical to baseline* | **14/20** | 0.867 |
| Unfiltered corpus, lr 2e-5 | `zh` shards 0–19, raw 5.76B | 94.7% | 0/20 | 0.174 |
| Filtered corpus, lr 2e-5 | same shards, 2.18B after gates | 89.9% | 0/20 | 0.231 |
| seq 4096, lr 2e-5 | same corpus | 90.6% | 0/20 | 0.154 |
| **lr 2e-6 (10× lower)** | same corpus | **91.5%** | 5/20 | 0.151 |
| **Shards the model never saw, lr 2e-5** | `zh` shards 200–207, 0.870B | **92.5%** | 0/20 | 0.162 |

**The `lr = 1e-12` row is the control that matters.** Same corpus, same loader, same
evaluation code — and the metrics are identical to the untrained baseline. Therefore the
data pipeline, the tokeniser, the packing and the evaluation are all innocent; the collapse
is caused by **the weight update itself**.

Data novelty is ruled out (92.5% on shards the model had never seen), learning rate barely
matters (91.5% at 1/10 the rate), and sequence length is irrelevant (90.6% at seq 4096).
Diagnosis: loss on every one of these corpora is **3.9–4.1** while the checkpoint's own
validation loss is **2.2** — the model is far outside its training distribution, gradients
are correspondingly large, and a single update pushes the weights out of the narrow basin
that happens to produce 26.3% repetition. **That 26.3% is an accident of one weight
configuration, not a robust capability.** The only remaining option was training from
scratch.

---

## Table 26 — rep-3 has no discriminative power early in training

From-scratch 500M run, step 9156 (**150M tokens = 3% of the planned budget**).

| Quantity | Value |
|---|---|
| loss at step 0 | **11.3617** (≈ `ln(65536) = 11.09` — confirms random init and correct label alignment) |
| loss at step 9156 | **4.8033** (−57.7%, monotone) |
| median output length | 144 chars |
| **rep3 / rep4 / d2 / eos** | **100% / 100% / 0.063 / 0–5** |
| **rep3 of the *random* initialisation** | **45.7%** |

The last row is the reason to distrust this metric. A freshly initialised model emits
near-uniform token noise, whose character n-grams are unlikely to recur — so its rep3 is
*lower* than a partially trained model's, which emits the high-frequency combinations of
natural language. **The two stages are not comparable on this axis.**

Decision: **rep-3 is removed from the criteria chain entirely** and is no longer logged.
Generation-side evaluation keeps four metrics (rep4 / length / d2 / eos), each of which has
a baseline going back to 2026-10-22. The from-scratch smoke gate instead requires:
loss < 60% of its initial value, loss < 6.0 absolute, and median length ≥ 30 — all three
passed on this run (11.36 → 4.80, 4.80 < 6.0, length 144).

---

## Table 27 — One metric cannot measure all registers

Character 4-gram repetition, measured on the same corpus that feeds training. The third
column is what happens if the Chinese-prose threshold (12%) is applied to the other
registers.

| Register | Normal rep4 baseline | Applying the 12% prose threshold |
|---|---:|---|
| Chinese prose | **0–3%** | ✅ appropriate |
| English | **~15%** | ❌ false positives |
| Code | **65–72%** | ❌ nearly everything rejected |
| Mathematics | **~55%** | ❌ nearly everything rejected |

**Cost of getting this wrong, measured.** `AI-MO/NuminaMath-CoT` was first filtered with
"intra-document 4-gram repetition ≤ 30%": **322,233 genuine step-by-step solutions were
discarded and only 3M tokens survived.** Replacing the repetition test with
"length ≥ 120 chars + at least 2 reasoning markers (`Step`/`Solution`/`\boxed`/`所以`/
`因此`/`解：`/`证明`/`⇒`/`$`/`\frac`) + exact-hash dedup" yields:

| Source | Kept | Docs | Pass rate |
|---|---:|---:|---:|
| `NuminaMath-CoT` | **0.384B tokens** | 843,669 | **99%** |
| `open-web-math` | **0.236B tokens** | 98,151 | — |

That is a **128× recovery** on the same source. Code gets an analogous substitution: newline
count ≥ 10, mean line length ≤ 120, brace/semicolon density ≥ 1.5%, and a code-line share
computed by one whole-text scan rather than a per-line regex loop.

---

## Table 28 — Sampling 900 documents over-estimates a profile by up to 6×

Audit sample (900 documents per profile) versus the yield actually obtained when the whole
profile is filtered.

| Profile | Sample estimate | **Actual yield** | Error |
|---|---:|---:|---|
| `cpp_plus` | 79.5% | **13%** | **6×** |
| `code_plus` | 90.8% | **46%** | 2× |
| `en` | 84.4% | **63%** | 1.3× |
| `en_plus3` | 0.1% | 0.2% | ✅ correct (100% near-duplicate of `en_plus`) |
| `math_merged` (954 MB) | — | **0** | no derivable solution steps |
| `math3` (856 MB) | — | **0** | same |
| `cosmopedia` (1.9 GB) | — | **7M tokens** | LLM-generated; 98% of documents exceed 40% rep4 |
| `math_mdmath` (172 MB) | — | **0** | 733,768 docs rejected as "too short" (paragraphs pre-chunked) |

**Lesson: a 900-document sample is not enough to estimate a profile's yield.** The sample
draws from a single shard, while quality varies by up to 6× across a profile's shards.

**Final corpus of the restart** — 11.146B tokens, 60 profiles, hard gates applied per register
(Chinese rep4 ≤ 12%, English ≤ 25%, code and mathematics use structural criteria instead),
cross-set 5-gram MinHash near-duplicate check (which flagged exactly one pair,
`en_plus` ↔ `en_plus3`, 100% overlap), and sentence-length dispersion ≥ 0.45:

| Register | In corpus | **Sampling weight (`--mix`)** | Target |
|---|---:|---:|---:|
| Chinese | 6.255B (56.1%) | **41.7%** | 40% |
| Code | 2.716B (24.4%) | **29.2%** | 28% |
| English | 1.274B (11.4%) | **20.8%** | 20% |
| Mathematics | 0.901B (8.1%) | **8.3%** | 8% |

The skew warning fired (Chinese 56.1% > 45%) and the sampling weights are set explicitly
rather than inherited from stock proportions. Model: `legacy · d1280 · L26 · heads16 ·
kv4 · hidden3456 · untied · 509,678,080 params` (verified by re-deriving the count from the
265 tensors of `M500L.latest.pt`: 425,789,440 + 83,886,080 embedding + 2,560 final
LayerNorm). Hyper-parameters: 16,384 tokens/step, 603,969 steps, lr 3e-4, warmup 2000,
cosine to 0.1×; 35,147 tok/s on one A800 80GB ⇒ ~78 h, ~¥429.

---

## Table 29 — Engineering pitfalls of this round, with the workaround for each

| Pitfall | Symptom | Workaround |
|---|---|---|
| `pkill -f` self-match (7 occurrences) | a script executed through `bash -c` contains its own pattern in its command line ⇒ it kills itself | split the keyword into two concatenated variables |
| Nested heredocs | outer `<<'REMOTE'` wrapping inner `<<'PY'` writes an **empty inner file with no error** | upload the inner script as a separate file |
| `ProcessPoolExecutor` cannot pickle a closure | `Can't pickle <function main.<locals>.work>` | move the worker to module level and pass arguments explicitly |
| Accidentally deleting `--corp` while editing argparse | `unrecognized arguments: --corp`; training never starts | insert new arguments, never `replace` a whole `add_argument` line |
| Upload times out although the bytes arrived | `subprocess.TimeoutExpired` at 7200 s while every chunk is already on the remote | concatenate by hand; do not re-upload |
| `ssh_run.py` appends `[exit code: N]` | `int(out.splitlines()[-1])` raises `ValueError` | take the last all-digit line |
| Per-document `decode()`/`encode()` | 8 processes emitted 92 MB in 10 min against a 17 GB target | use `decode_batch`/`encode_batch` |
| `re.sub(r"\s+","")` before counting English 4-grams | English words fuse into one string, repetition inflates; 98.8% of `cosmopedia` rejected | preserve word boundaries in English (collapse runs of spaces only) |
| Inline `python -c` through PowerShell | quoting is destroyed before Python sees it | write every script to a file first |
