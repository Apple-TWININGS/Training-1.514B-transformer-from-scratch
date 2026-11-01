# The persona line — committed artifacts

Everything a reader needs to check the persona line's numbers **without a GPU, a
checkpoint, or the rented A800**. Before this directory existed, the 260M `char` ladder
and the 336M BPE arm were scored entirely on a rented box and logged in a local
`XL_STATUS.md`; an external reviewer correctly called that weaker provenance than the
rest of the repository. This is the fix.

```
python research/results/persona-line/grade.py      # standard library only, ~1 second
```

That command re-derives every score in the table below from `exams.json` and **asserts**
each one equals the value the training harness itself recorded. It exits non-zero if any
arm disagrees.

## What is here

| File | What it is |
|---|---|
| `exams.json` | **The evidence.** 922 KB. All 300 exam questions once, plus every arm's **raw output for every question** (26 arms). Also the 176-item primary-school benchmark and its three arms. |
| `contamination.json` | Which exam questions are **also in the training corpus**, with the corpus answer and its weight. 55 of the 171 graded rows. Produced by `check_contamination.py`; consumed by `grade.py`. |
| `check_contamination.py` | The producer for the above. Re-runnable, standard library only — takes the corpus path as `--corpus`. |
| `school_exam.jsonl` | The 176 primary-school items, with `must` and the `ctrl=1` flag marking the 21 that are taught verbatim in the corpus. |
| `grade.py` | The re-derivation. Pure standard library. Grading rule is byte-identical to the harness, and it prints both scoring conventions **and** the contamination split. |
| `STATUS.md` | The full hand-off log from the training box (round-by-round decisions, failures, and the numbers each one produced). |
| `producers/` | The scripts that produced all of the above: the exam driver, the scorer, the school ruler, the distiller, the corpus pipeline, and `chentools.py`. |

`producers/` is committed because this repository's own rule is **artifact + producer +
allowlist, together, always** — a number whose producer is missing is not checkable, and
`tests/test_gitignore_tracks_results.py` exists because that failure mode is silent.

## Read this before quoting a number

Three axes decide what a persona-line score means, and **all three flip the
ranking of the same pair of models**. `grade.py` prints all of them.

### Axis 1 — a third of the exam is in the training corpus

Measured 2026-10-12 by `check_contamination.py`: **55 of the 171 graded questions
have their question text in the training corpus**, and **53 of those have the
corpus answer equal to the exam's `must`** — directly memorisable. The rate is
wildly uneven, and that is the problem:

| group | question in corpus | group size | rate |
|---|---:|---:|---:|
| 人格 | 10 | 10 | **100%** |
| 算术 | 7 | 7 | **100%** |
| 考卷 | 11 | 12 | 92% |
| 新批 | 8 | 10 | 80% |
| 课本 | 5 | 7 | 71% |
| 换皮 | 6 | 11 | 55% |
| 算术·分级 | 8 | 104 | 8% |
| 算术·表外 | 0 | 10 | **0%** |

Worst by corpus weight: `老姚是谁？` (21), `DEEPSEEK是什么？` (20), `你会开车吗？`
(17), `1+1=?` / `8+9=?` (13 — arithmetic table lookups the corpus teaches on
purpose in `arith_tables_400`).

**Of the 116 clean graded items, 106 are the arithmetic ladders.** The
non-arithmetic half of this exam — 50 items, 40 contaminated — cannot carry a
capability claim at all.

| arm | clean `/116` (106 are arithmetic) | corpus-text `/55` (recall) |
|---|---:|---:|
| `r22L` (260M char) | **103** | 47 |
| `r24b` (260M char) | 102 | 46 |
| `xlv2` (336M BPE) | 86 | **54** |

**`r22L` computes better; `xlv2` recalls better.** The tokenizer is the obvious
suspect and it lines up with the project's other measurement: column addition is
aligned character by character, and a BPE token spans ~1.16 characters.

### Axis 2 — the two scoring conventions disagree

`summary.graded` is **171** and *includes* both diagnostic arithmetic ladders
(`算术·分级` 104 + `算术·表外` 10). `_score_exam.py`'s own total is **57** and
*excludes* them. 171 = 57 + 104 + 10.

| arm | all groups `/171` | main only `/57` | `val_bpb` |
|---|---:|---:|---:|
| `r22L` (260M char) | **150** | 40 | 1.1338 |
| `r24b` (260M char) | 148 | 39 | 1.1338 |
| `r31b` (260M char) | 146 | 38 | 1.1338 |
| `xlv2` (336M BPE) | 140 | **49** | 1.0491 |
| `xlv1lr` (336M BPE) | 114 | 40 | 1.0491 |
| `xlv0` (336M BPE) | 58 | 21 | 1.0491 |
| `xlbase` (336M BPE, no SFT) | 4 | 4 | 1.0491 |
| `base` (260M char, no SFT) | 5 | 5 | 1.1338 |

### Axis 3 — the clean half still isn't a generalisation ruler

`xlv3` → `v3e60` (30,000 → 60,000 steps, same corpus) moved the clean half
**76 → 97 (+21)** while the primary-school held-out set moved **31 → 32 (+1)**.
Extra training genuinely helps on the clean half — so it is measuring something.
But the school set is held out on **content**, and the exam's clean items are
held out only on **question form**: the poems and facts are still in the corpus.
Content-level holdout is the stronger test, and only the school benchmark has it.

### Quote which ruler you mean

| ruler | size | the question it answers |
|---|---:|---|
| arithmetic ladders (`算术·分级` + `算术·表外`, 96% clean) | 114 | can it compute |
| memorisable block (the 55 contaminated graded rows) | 55 | does it recall the persona |
| primary-school held-out | 155 | does it generalise |

They give three different orderings. That is the finding, not a defect — and
`grade.py` refuses to pick one for you.

## The primary-school benchmark

| arm | control `/21` | held-out `/155` |
|---|---:|---:|
| `r24b` | 19 | 21 |
| `r31b` | 19 | 26 |
| `xlv2` | 21 | 32 |

The control items are **taught verbatim in the corpus**. They are not a score; they
**validate the ruler**. If a model fails them, suspect the ruler or the checkpoint load,
not the model. `grade.py` asserts at least 15/21 controls per arm for exactly that reason.

English is **0/48 for every arm, char and BPE alike** — identical across two different
tokenizers, which is what makes it a data gap rather than a capacity or tokenizer effect.

## Two honesty notes

1. **The 155 held-out items are consumed the moment you train on the same distribution.**
   A future score on *this* set proves nothing about generalization; re-draw a fresh
   held-out set before claiming a rise. Nothing in this directory exempts a new arm from
   that.
2. **The arithmetic ladders are the one place a tokenizer could be doing the damage.**
   Column addition in this corpus is aligned character by character; BPE tokens span
   ~1.16 characters. That hypothesis is **not yet tested** — it is a reason to be careful
   with the `/171` column, not a result.
