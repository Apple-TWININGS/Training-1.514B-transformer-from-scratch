## The research question

Prior comparisons of character-level and subword (BPE) tokenization for Chinese
confound three things at once: sequence length, vocabulary size, and the number of
training tokens. Under a strict **equal-FLOPs, equal-parameter** protocol, how much of
the reported difference survives — and **does the ranking by language-modelling loss
agree with the ranking by character-compositional competence?**

### H2 is the whole paper

> ### 🎯 **H2 — the two rankings disagree.**
>
> **The tokenizer that wins on BPB is not the tokenizer that wins on character-compositional
> probes.**
>
> This is the centre of the paper. Everything else in this repository — the equal-FLOPs
> protocol, the tokenizer-blind probes, the null control, the audit layer — exists to make
> this one comparison falsifiable. If H2 falls, the project has no contribution; that is
> the pre-registered kill condition, and it is stated as such in
> [`docs/research-plan.md`](docs/research-plan.md).

The other three are supporting:

| # | Hypothesis | Role |
|---|---|---|
| H1 | Under equal FLOPs and matched non-embedding parameters, the char-vs-BPE gap in language modelling is much smaller than the literature implies. | Establishes that the protocol is doing real work |
| H3 | A training-free diagnostic predicts H2, i.e. the compositional ranking can be forecast without training the models. | Makes the finding *actionable* rather than merely true |
| H4 | The preference depends on data scale — a crossover exists. | Scoping: how far the H2 result generalises |

### Boundary of the claim

See the [section at the top](#what-this-paper-does-not-claim) — it is above the fold on
purpose, because the boundary matters more than any table here. In one line: **H2 is a
negative claim about a selection procedure**, not a positive claim about which tokenizer
is better.

### Four protocol rules

1. **BPB, not perplexity.** Perplexity is per-*token*; changing the vocabulary changes
   what a token is, so PPL is **not comparable across tokenizers**. Every table reports
   bits-per-byte. See [`research/bpb.py`](research/bpb.py).
2. **Equal tokens, matched non-embedding parameters.** All tokenizers in a scale use
   identical `steps × batch × seq_len`; the Transformer body is therefore identical up
   to the embedding matrix. Total parameters still differ — that difference is the
   confound this protocol exists to control, and it is reported, not hidden:

   | Tokenizer | Vocab | Non-embedding | Total (L) | vs smallest |
   |---|---:|---:|---:|---:|
   | byte | 257 | 85,056,000 | 86,039,808 | — |
   | bpe-4000 | 4,000 | 85,056,000 | 88,914,432 | +3.3% |
   | bpe-8000 | 8,000 | 85,056,000 | 91,986,432 | +6.9% |
   | bpe-16000 | 16,000 | 85,056,000 | 98,130,432 | +14.1% |
   | char | 23,316 | 85,056,000 | 103,749,120 | +20.6% |
   | bpe-32000 | 32,000 | 85,056,000 | 110,418,432 | +28.3% |

   Total parameters span 28%, all of it in the embedding layer. **Parameter tables are
   generated from *measured* vocabulary sizes, never assumed ones.**

   > ### ⚠️ `char` is not the small-vocabulary arm — and that is a result, not an aside
   >
   > The ~6,000 "common Chinese characters" figure that gets quoted in tokenization papers
   > **does not hold on real corpora**. Measured on Chinese Wikipedia: **23,316 distinct
   > characters**. `char` therefore carries a *larger* embedding than `bpe-4000` or
   > `bpe-8000`, and its total parameter count sits above them, not below.
   >
   > Two consequences the paper must state rather than let a reviewer discover:
   >
   > 1. **"Equal parameters" here means equal *non-embedding* parameters.** The residual
   >    difference is entirely in the embedding matrix, it spans 28%, and it is reported in
   >    the table above rather than hidden. This is a deliberate choice, defended in
   >    [`docs/research-plan.md`](docs/research-plan.md) — the alternative (also reported)
   >    matches total parameters instead, which forces the Transformer body to differ and
   >    reintroduces the confound this protocol exists to remove.
   > 2. **It is a finding about the field's habit of assuming vocabulary sizes.** A study
   >    that hard-codes ~6,000 characters and does not measure will mis-size the char arm
   >    by a factor of four in the embedding — and the error lands entirely on the arm the
   >    study is usually arguing about.
   >
   > The vocabulary sizes in this table are read from the built tokenizers at runtime.
   > There is no constant anywhere in this repository that says how large `char`'s
   > vocabulary is.

3. **Report the epoch spread.** Equal tokens means unequal text coverage — the same 2B
   tokens correspond to different amounts of Chinese depending on granularity. Measured
   on the 330M-character corpus (`corpus_version 3b93269852cf`):

   | Tokenizer | tokens/char | bytes/token | corpus tokens | **epochs @ 2B** |
   |---|---:|---:|---:|---:|
   | byte | 2.546 | 1.00 | 840,308,359 | 2.38 |
   | char | 1.001 | 2.54 | 330,337,950 | 6.05 |
   | bpe-4000 | 0.865 | 2.94 | 285,489,243 | 7.01 |
   | bpe-8000 | 0.766 | 3.32 | 252,790,961 | 7.91 |
   | bpe-16000 | 0.694 | 3.67 | 229,096,344 | 8.73 |
   | bpe-32000 | 0.638 | 3.99 | 210,426,807 | **9.50** |

   The 330M-character corpus size was chosen so that **every** tokenizer stays under 10
   epochs; a smaller corpus would push the coarse tokenizers into repeated passes and
   contaminate granularity with repetition count.

   > ### The reversed sign you have to say out loud
   >
   > Read the `epochs @ 2B` column again: **the *finest* tokenizer gets the *fewest*
   > epochs.** `byte` sees the corpus 2.38 times; `bpe-32000` sees it 9.50 times. So
   > under an equal-token protocol, **repetition count is itself correlated with
   > granularity** — and it points the opposite way from the granularity axis.
   >
   > That is a confound this protocol *creates*, and the honest move is to declare it
   > rather than hope nobody notices:
   >
   > | | |
   > |---|---|
   > | **The confound** | Coarse tokenizers could win on BPB by memorising repeated text rather than by modelling better — which would fabricate the "coarse is better" half of the ranking. |
   > | **Its guard** | Rule 4 below. `overfit_gap` and `val_bpb_rising` catch the signature (validation rising while training falls). |
   >
   > **Rule 3 and rule 4 are one argument, not two.** Rule 3 declares the exposure;
   > rule 4 is what makes it survivable. The main experiment must therefore report the
   > **joint** distribution of epoch count and overfit signal — a table of `epochs` next to
   > a claim that overfitting "was checked" is not evidence.

   > All six report the **same byte ledger — 840,308,359** — which is what makes BPB
   > comparable across them: the denominator is the sum of token byte-lengths. Any
   > deviation means that tokenizer dropped or double-counted text and the main table
   > is void. `tests/test_token_cache.py` asserts this.
   >
   > These are measured, not extrapolated. An earlier revision of this table carried
   > hand-copied numbers from an older corpus build, uniformly ~2% low.

4. **Guard against differential overfitting.** Higher-epoch tokenizers could win by
   memorisation. Every run records train and validation BPB at matched intervals;
   `overfit_gap` and `val_bpb_rising` flag the signature (validation rising while
   training falls), which would invalidate the BPB ranking itself. This is the guard for
   rule 3's declared confound — see the box above.

   > ⚠️ **`val_bpb_rising` does not actually work as a divergence indicator, and the
   > wording above still assumes it does.** Measured: on the A800, **10 of 18** completely
   > normal L-tier runs (**56%**) have `val_bpb_rising = True`. A flag that fires on the
   > majority of healthy runs cannot distinguish divergence from noise, and quoting it as
   > "the guard fired" is not evidence either way. What a real divergence looks like is
   > measured too: within one variant `val_bpb` spanned **1.33–8.63** with train and val
   > rising **together** (`pilot-l-md` on the 5090, `docs/runbook-pilot.md` §6.9) — the
   > joint rise is the signature, not the val curve alone. See
   > [CURRENT STATE](#current-state) (c) 3.

   > ⚠️ **One thing on this guard is not yet explained and is listed as a gap.** The two
   > corpora disagree about the sign of the train/val relationship: `wiki-330m` reports
   > validation BPB *below* training BPB (`val − train = −0.024`) while `md-mix` reports
   > the ordinary direction (`+0.21`, and as low as `+0.05` depending on the variant). It
   > does not touch the probe comparisons, but it should be understood before the overfit
   > diagnostic is *quoted as evidence* in the paper.

---
