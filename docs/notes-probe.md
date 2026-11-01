## A second ruler: the notes probe (measured, then audited)

> ✅ **Status update — this ruler has now been run, on five tiers.** The earlier revision of
> this section was titled "*not yet validated on any model*" and said the claim "it has
> resolution" rested on a construction-level argument only. That is **no longer true** and
> **the experiment must not be re-proposed as outstanding.** Measured
> (`research/results/notes-probe-eval.json`, report `research/results/notes-probe-mc.md`,
> 232 finished MC items, chance 0.25):
>
> | Tier | `mc_acc` | 95% Wilson |
> |---|---:|---|
> | base (`char`, `e1e04d02`) | 0.4353 | [0.373, 0.500] |
> | `cpt_old` (md-mix) | 0.4310 | [0.369, 0.495] |
> | `cpt_new` (classics-mix, 376 steps) | **0.3534** | [0.295, 0.417] |
> | SFT | 0.4267 | [0.365, 0.491] |
> | DPO | **0.5172** | [0.453, 0.581] |
>
> **All five tiers clear the 0.25 chance rate** (none has a Wilson interval covering 0.25,
> and no tier is below chance). The spread is **0.1638 = 38 items** of 232 — far above the
> one-item resolution limit — so a ruler that could not separate *anything* would not look
> like this. Per-item vs. bulk drift is **0.0** on every tier, so the per-item vectors and
> the aggregate agree exactly.
>
> Two things this does **not** buy, and they are still the honest read: the tiers differ, but
> `base`/`cpt_old`/`sft` are statistically indistinguishable from each other (paired McNemar
> p ≥ 0.26 on the pre-existing panel convention), so this is evidence the *ruler resolves*,
> not evidence that any training stage *gained knowledge*. And the weaknesses listed below
> (items 2–7) stand unchanged.

The panel above is a ruler with a known contamination. So a second one was built from the
author's own notes, with the one property that matters: **no probe text has ever entered any
training corpus.** `research/notes_probe.py`, results in `research/results/notes-probe.json`.

| Family | Items | Mean prompt length (chars) |
|---|---:|---:|
| `cloze_acronym` | 59 | 47.5 |
| `cloze_quote` | 62 | 50.1 |
| `cloze_number` | 55 | 53.1 |
| `cloze_latin` | 24 | 52.3 |
| `code_run` | 23 | 240.8 |
| `code_expr` | 43 | 172.0 |
| `code_fill` | 113 | 986.2 |

**379 raw items + 232 finished multiple-choice items**; `audit_items` reports **zero
violations** (verbatim-recoverable, no leakage, single occurrence, equal-length
distractors — **97.7% of the finished MC items are exactly equal length**). Code items are
**179 of 379 = 47.2%**, where this project's corpora previously had **0%** code. Their gold
answers come from **actually executing the code**, not from copying the comment — the
original note says `# 输出 65432` on the same line and the comment is stripped from the
prompt. Guarded by 27 assertions in `tests/test_notes_probe.py`.

**Everything below is a weakness, and all of it must be written down:**

1. ~~**It has never been run through the four stages**, so "it has resolution" is currently
   only a construction-level argument.~~ → ✅ **Done, on five tiers** (see the status block
   above). The construction-level check is kept for contrast, not as the current state: on a
   toy model (1.05M parameters, byte vocabulary, `block_size` 128, CPU) `cloze_mc`'s first 40
   items score `mc_acc` 0.375 against a 0.25 chance rate and `code_expr_mc`'s first 25 score
   0.240 (≈ chance) — that demonstrated the plumbing and nothing more, which is exactly why
   the real 232-item run was needed.
2. Generative fill-in-the-blank may still be on the floor: "tier 1 = 136/200" only means
   the continuation is *constrained*, not that a 110M model emits it verbatim.
3. **Quoted-string answers (62 items) are not strictly unique** — a paraphrase is also
   semantically right, and verbatim matching would mark it wrong. The MC formulation is
   unaffected.
4. **Code items come from very few notes**: every `code_run` / `code_expr` item is from the
   *same* Python note. Of 523 code blocks, only ~23–43 can be executed locally, produce a
   deterministic output, and not carry the answer in the source — so this is closer to a
   quiz on one note than a cross-note measurement.
5. **`code_fill`'s load-bearing verification covers only 5/113 (4.4%)**: the other 108 have
   gold lines taken verbatim from the source, but "is this line uniquely inferable?" has no
   mechanical evidence, so they may be easier than intended.
6. **It did not catch the note being wrong** — the plan hoped it would. Of 32 items whose
   note writes the value in a comment, note and execution **agree 32/32**. So on this corpus
   "gold must come from execution" shows no cost yet, and **cannot be quoted as a validated
   necessity**.
7. **Integration trap (measured):** code prompts are hundreds of characters long, and
   feeding them straight to the unmodified `PT.mc_accuracy` raises
   `AssertionError: input exceeds block_size` (reproduced at `block_size=128`). Use
   `NP.score_mc_items` instead, which left-truncates internally. The cloze families can be
   fed directly.

---
