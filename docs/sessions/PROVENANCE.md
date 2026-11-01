# Provenance and licensing

Every asset in this repository, where it came from, and what was deliberately left
out. Kept because a reviewer — or a future collaborator, or future-you — will ask.

---

## 1. Code origin

| Path | Origin | License |
|---|---|---|
| `models/`, `data/`, `train.py`, `generate.py`, `mini_transformer.py`, `rag.py`, `quantize.py`, `dashboard.py`, `tests/test_attention.py`, `tests/test_config.py`, `tests/test_dataset.py`, `tests/test_paged_attention.py`, `config.yaml` | Seeded from the author's earlier from-scratch Transformer teaching project | MIT (author) |
| `metrics/` (`entropy.py`, `compression.py`, `controls.py`, `bootstrap.py`, `bayesian_equivalence.py`), `tests/test_entropy.py`, `tests/test_controls.py` | Adapted from a **sibling study** on Classical Chinese vs. programming languages (its `src/usem/` module). Files were **copied and re-imported**, not merged. | MIT (that study's authors) |
| `research/` | Written for this project | MIT (author) |
| `docs/research-plan.md`, `docs/engineering-roadmap.md` | Written for this project | MIT (author) |

### Why no git history was merged from the sibling study

The sibling project's git history contains an abstract that presented
synthetic-pipeline **target values** as findings. Rather than merge that history (which
would embed those numbers in this repository's history permanently, recoverable by
anyone running `git log -p`), the reusable modules were **copied as plain files** and
committed fresh.

Consequence: `git log` here starts clean. `metrics/` imports were rewritten from
`src.usem.*` to `metrics.*`.

---

## 2. Deliberately excluded

| Excluded | Reason |
|---|---|
| Sibling study's `docs/abstract.md`, `paper/`, generated PDFs | Presented unmeasured target values as results |
| Sibling study's `src/human_experiment/`, `docs/IRB_protocol.md`, training curricula | This project involves no human subjects |
| Sibling study's `results/` (tables, figures, supplementary) | Computed over **synthetic** corpora; not meaningful here |
| Sibling study's `data/human_experiment.csv` | Synthetic participant data |
| Sibling study's `data/raw/cc_corpus/*.txt` | **Not real texts.** Randomly sampled from a 45-character alphabet under a Zipf distribution; only the filenames resemble 左传 / 史记 / 唐奏议 / 宋散文 / 明公文. Real classical Chinese must be re-acquired. |
| `corpus_三国演义.txt`, `corpus_西游记.txt` | The two files were **byte-identical** (same SHA-256), and the file named 三国演义 contained a Project Gutenberg edition of *Journey to the West*. Mislabeled duplicates add no corpus. |
| `checkpoints/*.pth`, `training_curve.png`, `*.bak`, `*_err.txt` | Build artifacts, regenerable |

---

## 3. Corpus and data licensing

| Asset | Status | Redistributable here? |
|---|---|---|
| `docs/reports/training_data.txt` | Author's own Chinese technical notes (~0.1M tokens) | ✅ author's copyright |
| `data/大模型科学与工程.md`, `data/计算机科学与技术.md` | Author's own compiled Chinese notes | ✅ author's copyright |
| **Own Chinese narrative** (`corpus/classics-mix` story split — 10 files / 100,655 Chinese chars, genre tag `【体裁】陈深的世界`) | **Conceived and owned by the author (夜神月GSK). The story prose itself was written jointly by the author and an AI assistant.** Not in this repo: rebuilt from local files by `data/pipeline` | ✅ author's copyright |
| **Ultra-FineWeb-zh** (planned pretraining corpus) | Not in this repo; downloaded by script | ⚠️ Apache-2.0 for the collection, but the dataset card requires checking **each upstream source's** license individually |
| Classical Chinese texts (planned evaluation domain) | Not in this repo; to be acquired from [ctext.org](https://ctext.org) via its API | ✅ texts are public domain; cite ctext.org as the source |
| **`data/decomposition-ids.tsv`** (IDS decomposition of 汉 → ⺢ 又) | **In this repo.** Derived from [`amake/cjk-decomp`](https://github.com/amake/cjk-decomp), itself derived from the Unihan `kIDS` field | ✅ **Apache-2.0** — redistributable with attribution, and the attribution is in the file header |
| **`data/decomposition-rs.tsv`** (Unihan radical + residual stroke count, `kRSUnicode`) | **In this repo.** Derived from the Unihan database (`Unihan_IRGSources.txt`) | ✅ Unicode licence (permissive); kept only as the **recorded negative result** — see below |
| Course-platform (MOOC) note derivatives | **Not in this repo** | ❌ derived from a platform's course material — usable locally, **not redistributable** |
| Personal creative writing / private photographs | **Not in this repo** | ❌ personal material |

**Authorship of the author's own corpora — stated exactly, including the AI collaboration.**
The corpus author is **夜神月GSK** (the author of this repository). Both the Chinese study
notes (Bilibili column, `mid 9759209` → `corpus/notes-bili`) and the Chinese narrative
(`corpus/classics-mix` story split) are the author's own original work, with one part
called out separately because it would otherwise be misdescribed:

- the **study notes** are the author's own writing, with no AI collaboration; and
- the **narrative** was conceived, directed and owned by the author, while the story
  *prose* itself was written jointly by the author and an AI assistant.

In the author's own words: **「作者夜神月GSK 原创；故事部分为作者与 AI 助手共同创作」**.

This is recorded as a **disclosure**, not a disclaimer. "Chinese narrative produced by
human + AI collaboration" is itself a meaningful corpus domain — and it is the domain in
which the SFT experiments actually measure persona leakage (`docs/reports/研究报告-十问对照-基座vsSFT.md`
§5: the `continue` channel emits 陈深 / 夜神月, the `问：/答：` channel never does). Any
description that flattens this corpus into "purely human-written" would be wrong about
both the authorship and the thing being measured.

**Rule applied:** a corpus may only back a *headline* experiment if a third party can
obtain it. Anything that cannot be redistributed is limited to auxiliary analysis and
must be disclosed as such.

**Why two decomposition tables ship, when only one is used.** The sub-character arm needs
a *decomposition*, not a *classification*. Unihan's `kRSUnicode` gives every character a
radical and a residual stroke count, which looks like decomposition and is not: measured on
this corpus, the 9,956 characters that have data land on only 2,032 distinct (radical,
residual) pairs, so **91.5% are ambiguous** — a tokenizer built on it comes out *longer*
than `char`, for reasons that have nothing to do with tokenization. `kIDS` (via
`cjk-decomp`) gives the actual recursive structure, and that is what `subchar` uses.
`decomposition-rs.tsv` (30 KB) is kept deliberately: it is the evidence for that negative
result, and re-deriving it means re-downloading a 40 MB Unihan archive.

### MNBVC: how the corpus was deduplicated, and how that was verified

The Chinese pretraining corpus is built from **MNBVC** (41.77 GB of raw `.jsonl.gz`,
12 top-level categories). MNBVC ships **dedup metadata computed by the publisher**, and the
pipeline uses those flags rather than re-deriving them: document level `是否重复文件`
(duplicate file) / `是否待查文件` (flagged for inspection); paragraph level `是否重复`
(duplicate) / `是否跨文件重复` (duplicate across files) / `md5`. Three quality gates are
applied on top: a placeholder blacklist (`模块内容加载中`, `this.p=`, `404`, …), a
Chinese-character share ≥ 30%, and a body length ≥ 50 characters.

Result: **17,323M characters ≈ 11.2B tokens** (1.54 chars/token) across 10 categories.

**The publisher's flags are not taken on trust.** Duplicate rate is recomputed
independently with paragraph-level `blake2b` hashes over 20,000 paragraphs drawn from both
the raw and the cleaned corpus: **blog 10.41% → 0.04%**, **book 2.40% → 0.56%**.

**What this does not fix, stated because it matters.** Deduplication removes *verbatim*
repeats, not *sentence patterns*. Template-phrase density (hits per 10,000 characters)
does not fall — wiki 6.9 → 7.2, news 7.6 → 7.7, book 5.0 → 7.4, blog 4.8 → 7.7 — and
sentence-length dispersion drops in all four categories. The length and Chinese-share
gates preferentially discard short conversational text, so the surviving corpus is
**more formal** than the raw input. The absolute level (~7 per 10k characters) is within
the normal encyclopaedic/news range (the `med` category measures **39.8**), so the corpus
is usable; "insufficient colloquial register" is a known limitation of this pipeline, not
a property that deduplication was expected to change.

### The 2026-10-23 pretraining corpus: per-register gates and cross-set near-duplicate detection

The corpus used for the from-scratch restart is **not** the MNBVC-derived one above. It is
assembled from two places:

| Component | Where it lives | Size |
|---|---|---|
| `corpus-65k` (40 profiles: `zh`, `en`, code in four languages, mathematics, novels, news, `ic2_*`, dialogue, QA, medical, forum) | A cloud instance (`gpu.env.b1b`, one A800), downloaded and tokenised by an earlier agent | 47 GB on disk, **14.767B tokens** in the 40-profile manifest |
| Own cleaned Chinese (`zh-65k` = `chinese-fineweb-edu-v2` shards 0–19, `zh-new-65k` = shards 200–207) | Same instance, cleaned here | **3.049B tokens** after gates |

**Corpus licences** — these are third-party collections and are **not redistributed in this
repository**. `chinese-fineweb-edu-v2` and `opencsg` collections are Apache-2.0 for the
aggregate but require checking each upstream source; the `corpus-65k` profiles retain the
licence of whatever they were scraped from and are **not** uniformly redistributable.
`NuminaMath-CoT` (Apache-2.0) and `open-web-math` (ODC-By) are the two mathematics sources
added this round. Anyone re-running this pipeline must re-acquire the corpora.

**Three gates are applied, and each is register-specific.** The single most expensive
mistake of this round was applying one metric to every register:

| Register | Acceptance test |
|---|---|
| Chinese prose | body ≥ 50 chars, Chinese-character share ≥ 30%, **intra-document 4-gram repetition ≤ 12%**, sentence-length dispersion ≥ 0.45 |
| English | same, but **rep4 ≤ 25%** and **word boundaries preserved** before counting n-grams |
| Code | newline count ≥ 10, newline density ≥ 3 per KB, mean line length ≤ 120, brace/semicolon density ≥ 1.5%, code-line share ≥ 30%, Latin-character share ≥ 40%. **No rep4 test.** |
| Mathematics | body ≥ 120 chars, **at least 2 reasoning markers** (`Step` / `Solution` / `\boxed` / `所以` / `因此` / `解：` / `证明` / `⇒` / `$` / `\frac`), exact-hash dedup. **No rep4 test.** |

Why the distinction is not cosmetic: the normal rep4 level differs by an order of magnitude
across registers — Chinese prose **0–3%**, English **~15%**, code **65–72%**, mathematics
**~55%**. Applying the 12% prose threshold to code or mathematics rejects essentially
everything. Measured cost on `AI-MO/NuminaMath-CoT`: **322,233 genuine step-by-step
solutions discarded, 3M tokens surviving**; after switching to the reasoning-marker test the
same source yields **0.384B tokens from 843,669 documents (99% pass rate)** — a 128×
recovery. An analogous substitution is used for code, because minified JavaScript (the
`code` profile detected in the previous round: 0 newlines, 3.85% brackets) otherwise passes
a plain repetition test that a real source file also passes.

**Cross-set near-duplicate detection.** Exact hashing only catches verbatim repeats, and the
corpus contains re-filtered variants of the same source (`en` / `en_plus` / `en_plus3`,
`cpp_plus` / `cpp_plus3`, `qa` / `qa2`). Each document is therefore reduced to a **64-element
MinHash signature over 5-character shingles**; two documents whose signatures agree in ≥ 80%
of positions are treated as near-duplicates, and when two whole profiles overlap by more than
10% only the larger one is kept. Result on 60 profiles: **exactly one pair flagged** —
`en_plus` ↔ `en_plus3`, 100% overlap — and `en_plus` (6M tokens after its own gates) was
dropped. Every other pair measured 0%.

**Sampling is not measurement.** A 900-document sample per profile was used to predict yield.
It was wrong by up to **6×** (`cpp_plus` predicted 79.5%, actual **13%**; `code_plus`
predicted 90.8%, actual **46%**), and three profiles predicted to be substantial yielded
**nothing** (`math_merged` 954 MB → 0, `math3` 856 MB → 0, `math_mdmath` 172 MB → 0).
The audit sample draws from a single shard, while yield varies by several-fold across a
profile's shards. **Yields quoted in this repository are measured over the whole profile,
never extrapolated from a sample.**

**Final composition and sampling weights.** Stock proportions are Chinese 56.1%, code 24.4%,
English 11.4%, mathematics 8.1%. Because the intended model is not to be lopsided, the
training mix is set **explicitly** rather than inherited from stock proportions: Chinese
**41.7%**, code **29.2%**, English **20.8%**, mathematics **8.3%**. The skew check (warn above
45%) fired on the stock Chinese share, which is why the override exists.

---

## 4. What "seeded from" means in practice

The teaching project and this repository share files, but **this repository is the
single source of truth** for the paper. The original copy is not kept in sync and
should not be edited for research purposes — divergence between two copies of the same
codebase is a reproducibility hazard, not a convenience.
