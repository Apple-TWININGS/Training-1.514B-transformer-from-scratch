## CURRENT WORK — the persona line: 260M `char`, then 336M BPE

> **Added 2026-10-12.** This is a **second line of work inside the same repository.** It
> uses the same harness (`research/posttrain.py`, `research/sft_eos.py`, the tokenizer
> bundles, the resumable sweep runner) but its object is a **single character's persona and
> a hand-built SFT corpus**, not the granularity ranking the rest of this README is about.
> It is written down here for three reasons: the code it depends on is this repo's; three of
> its findings are **exportable traps** rather than persona trivia (the `EOS_ID` and
> `.last.pt` bullets in [Engineering traps](#engineering-traps-this-repo-documents-and-guards-against));
> and work that runs for thirty rounds in this repository and is not written down here gets
> re-discovered by someone else.
>
> ⚠️ **Provenance is weaker than for everything else in this document.** No artifact below
> is committed to this repository. The exam outputs live on the rented A800
> (`/root/autodl-tmp/sft250m/exam{22,24,25,26,27,28}.json`, one file per round), the frozen
> per-round corpora under `/root/autodl-tmp/sft250m/sft-qa5-r*.json`, and the running log is
> `D:\my_projects\_dsh_gpu\XL_STATUS.md` (a local, uncommitted file). These numbers are
> **measured but not committed** — the same distinction [CURRENT STATE](#current-state) (d) 6
> draws for the textbook-source counts. They are not reproducible from a clean checkout.

### The two model lines

| | **250M `char`** | **XL 336M, BPE** |
|---|---|---|
| unique parameters | **260,550,656** | **336,914,432** |
| `n_layer` / `n_embd` / `n_head` | 18 / 1024 / 16 | 24 / 1024 / 16 |
| `block_size` | 1024 | 1024 |
| tokenizer | `char-pad32000` — real vocab 23,316 → pad 32,000 | `bpe-32000-pad32768` — real vocab 32,000 → pad 32,768 |
| corpus | hand-built Q&A + story corpus, weighted by a multiplier table | `mnbvc-big`, `corpus_version ea33494d0e6a` |
| weights | `checkpoints/runs/5bb19dbc4c31875e.pt` (the SFT base) | `checkpoints/runs/170acf62cc8c0ac8.{last,best}.pt` |
| state | 31 SFT rounds, `r4b` … `r31b`; **`r31b` closes the 250M line** | **✅ pretraining complete, 2026-10-12 04:16** — `205156/205156`, `val_bpb` **1.0491**, `val_ppl` **17.2**, `non_emb` 302,311,424, 2.98B corpus tokens at **50,762 tok/s**. Best snapshot `val_bpb` **1.0261** (step 184,000) |

⚠️ **Both parameter counts are the `data_ptr`-deduplicated ones**, and the naive
`sum(v.numel() for v in state_dict.values())` **disagrees with both of them** — it gives
**293,318,656** for the 250M and **370,468,864** for the 336M, because
`transformer.wte.weight` and `lm_head.weight` are *the same tensor under two keys*:

```python
# models/gpt.py, GPT.__init__
self.transformer.wte.weight = self.lm_head.weight
```

Equal `numel()` on the two keys is **not** a test for tying — the test is `data_ptr`
equality. (An earlier revision of this section got it wrong in exactly that way: it read
370,468,864 off the `state_dict`, concluded the embeddings were untied, and "corrected" the
336M label that was right all along.) Budget optimizer state off the deduplicated count, or
you over-provision by one embedding matrix — for the 336M that is **33,554,432 parameters**,
i.e. **402 MB** of full-finetune state (fp32 weights × 4 bytes plus two AdamW moments × 8).

**Three XL files exist and they are not interchangeable** — worth stating because the
progression bug described in [Engineering traps](#engineering-traps-this-repo-documents-and-guards-against)
turns on exactly this distinction:

| file | what it is | `meta` |
|---|---|---|
| `170acf62cc8c0ac8.pt` (1,348 MB) | **the final model**, written by the trainer at the end of the run | ✅ has `meta` incl. `corpus_version` — usable as `--init` as-is |
| `170acf62cc8c0ac8.best.pt` (1,348 MB) | best-`val_bpb` snapshot, **step 184,000** (`val_bpb` 1.0261) | ✅ has `meta` — but it is *not* the final weights |
| `170acf62cc8c0ac8.last.pt` (4,043 MB) | **resume** checkpoint, last written at **step 204,000**, carries optimizer state | ❌ **no `meta`** — must be converted first |

### The exam ruler

`_eval_sft250m.py` — **300 fixed questions, 171 of them mechanically graded** (all 300 are
recorded; the ungraded ones are kept as qualitative evidence). Decoding is greedy with a
hard 3-gram ban and stop-on-EOS, i.e. the same ruler the chat front end uses — so a score
cannot be bought by sampling luck. `n = 64` tokens per question.

| arm | correct / 171 | note |
|---|---:|---|
| `base` (`5bb19dbc…`, no SFT) | **5** | `eos_rate = 0.0` — the base never emits EOS |
| `r16b` | 130 | |
| `r21b` | 144 | |
| **`r22L`** | **150** | best total in the entire ladder |
| `r23b` | 144 | |
| `r24b` | 148 | arithmetic champion — 100/104 on the graded arithmetic ladder |
| `r25b` | 134 | the falsified arm — see below |
| `r26b` | 145 | best paraphrasing ("换皮") score |
| `r27b` | 141 | hardware / refusal / biology champion |
| `r28b` | 136 | the only arm that writes letters |

Every SFT arm reaches `eos_rate = 1.0`; the base sits at **0.0**. **EOS is learned here,
not inherited** — which is what makes the `EOS_ID` trap below so expensive.

### The central negative result: adding content costs score, monotonically

| | `r24b` | `r26b` | `r27b` | `r28b` |
|---|---:|---:|---:|---:|
| total / 171 | 148 | 145 | 141 | 136 |
| arithmetic (graded ladder) | 100 | 98 | 96 | 94 |
| weighted rows N | 164,779 | 179,343 | 188,646 | 193,333 |
| epochs @ 11,900 steps | 2.30 | 2.11 | 2.01 | 1.96 |

**Twelve points lost, nine of them in arithmetic.** The one group that *improved* was
换皮 (3 → 5 → 6). The reading is therefore **dilution, not corruption**: nothing was
broken, the new rows took share from the old ones. `r29` — byte-identical corpus, steps
11,900 → **14,000**, so epochs 2.32 ≈ `r24b`'s 2.31 — is the decisive test:
back to ~148 ⇒ pure dilution, buyable with steps; ~142 ⇒ half and half; ~136 ⇒
interference, and content stops being added.

**Epochs here are a row-sampling unit, not a token unit.** `research/posttrain.run_sft`
draws `batch` rows **with replacement, one row per sequence slot**:

```python
picks = [enc[rng.randrange(len(enc))] for _ in range(batch)]
width = max(len(i) for i, _ in picks)      # width is per-batch, not seq_len
```

so `epochs = steps × batch / N` and the number is **tokenizer-independent**. Cross-checked
against the recorded values — `11900 × 32 / 164779 = 2.311` (recorded 2.31) and
`11900 × 32 / 202912 = 1.877` (recorded 1.87). The corollary matters the moment a recipe is
moved from `char` to BPE: **do not rescale the step count to compensate for the tokenizer.**
(`seq_len` is used only to truncate, and truncation is **tail-first** — `ids[:seq_len + 1]`
cuts the *end*, which is where the EOS sentinel lives. A row longer than the budget loses
its EOS and teaches the model to never stop. The largest row in this corpus is 317 tokens
against a 513 budget, so neither tokenizer truncates — but the margin is why the corpus
was kept to short answers.)

### What has been falsified

| Hypothesis | Test | Result |
|---|---|---|
| "the arithmetic share is over-weighted — cutting `scratch` from ×3 to ×1 will free budget for new content" | 13-level graded arithmetic ladder, `r24b` → `r25b` → `r26b` | **Falsified.** The ladder went **100 → 88 → 98** while `r25b`'s total fell to 134. Losses concentrated in the low-repetition templates (L1–L5 addition and L11 held at 8/8; L9 division and L12 two-digit borrowing dropped 3). Two failure modes survived verbatim in the outputs: the scratchpad **vanishing** (`5×6=?` → `24。`) and wrong in-column arithmetic (`74×5=?` → `十位 5×7+2=36`, should be 37). **The ×3 on `scratch` is load-bearing; it was restored.** |

A second falsification, smaller but repeatable: a full 81-entry multiplication-table probe
(`n = 64`) scored **r24b 76/81 → r26b 74/81 → r27b 70/81**. The errors cluster on products
≥ 24 and land on **neighbouring** entries (`4×8=32` → `24`), and the table is
order-dependent (`6×7='35。'` while `7×6='42。'`).

> ⚠️ **A number that stood here has been retracted.** The first telling of this result
> justified "it is not a coverage problem" by claiming `6×7=?` has **632 weighted
> occurrences**. Re-measured on the frozen 202,912-row `r31` corpus, that is false under
> every definition tried: the prompt contains the substring `6×7` **118** times, and is
> *exactly* `问：6×7=?` only **11** times (`问：7×6=?`: 15). What survives — and is the
> actual argument — is a **relative** one. The corpus carries ~11,500 two-operand
> multiplication rows (10,250 of the shape `问：N×N=?`, plus 420 with the full-width `？`,
> 384 `等于多少`, 384 `等于几`, 89 with no question mark) spread over **2,611 distinct
> operand pairs** under the strict form — about **4 rows per pair**. `(6,7)` at 11–15 rows
> is therefore **above** average coverage, and the *failing* entries are not the
> under-covered ones. "Add more multiplication rows" is still unattractive as a remedy, but
> that conclusion now rests on a measured distribution rather than on a single wrong number.

### What has been accepted (each with a before/after on its own probe)

| Batch | Probe | Before → after |
|---|---|---|
| `hardware` | 41 hand-written rubrics + a 77-word domain lexicon | **3/41 → 40/41**; domain-term rate 22% → 62% |
| `bio` | 9 entity facts | **3/9 → 9/9** |
| `longform` | 5 long-form prompts | **1/5 → 4/5**, mean length 13 → 123 characters |
| `nofab2` | 30 taught refusal prompts **plus 12 over-refusal controls** | **7/30 → 30/30** with **0/12** over-refusal; exam refusals 3/300 → 2/300 |
| `writeform` | taught `写一封X` shells vs **unseen** ones (`_writeform_generalize.py`: 10 taught / 15 unseen `X`) | before the fix an **unseen** `写一封求职信` returned **19 tokens** where the **taught** `写一封情书` produced a **199-character** letter — i.e. what had been learned was 40 prompt strings, not the shell. After the fix, taught **and** unseen shells both produce full letters (see the collapse caveat below) |

⚠️ `writeform` generalised but **its templates collapse**: an unseen 贺信 (congratulation
letter) reproduced the taught 情书 (love letter) almost verbatim. Generalisation of *length
and register* is not generalisation of *content*, and the probe as written cannot separate
the two. A related and sharper result: `写一封家书` (taught) produced a full, coherent
letter, while `写一封给你父亲陈深的家书` (unseen shell, and a prompt that pulls
toward the persona's own name) produced repetition — the failure was **shell coverage plus
name interference**, not a length limit. Raising the token budget made it *worse*.

### The shell-coverage audit — the largest structural gap in this line

A "shell" is a question template: `什么是X` / `X是什么` / `介绍一下X` / `X是谁` / `谁是X`.
Auditing the **2,291 plausible-noun entities that already have a definition** in the corpus:

| shell | entities covered |
|---|---:|
| `什么是X` | 67% |
| `X是什么` | 29% |
| `介绍一下X` | 20% |
| `X是谁` | 1% |
| `谁是X` | **0%** |
| **all five shells** | **0 entities** |
| partially covered | 2,291 |

**Root cause: each batch was authored against a single shell template.** Under a character
tokenizer those five are entirely different prompts sharing no tokens, so an entity
"defined two hundred times" can still be at zero for four of the five ways of asking for it.
This is why `r30` carries a 469-row shell-fill batch.

The cleanest instance of the same shape is the `AI`-concept batch, and it is measurable
across the frozen corpora because both sides of the change were kept. **Frequency and
coverage pulled in opposite directions:**

| term | prompts containing it, `r24` (*before*) | split `story:` / `note:` / other | *definition* prompts, `r24` | *definition* prompts, `r28` (*after*) |
|---|---:|---|---|---|
| `人工智能` | **146** | 36 / 22 / 88 | `什么是人工智能` **0**, `人工智能是什么` **0**, `介绍一下人工智能` 33 | **21 / 21** / 33 |
| `GPU` | **93** | 11 / 16 / 66 | **all three shells 0** | **21 / 21** / 10 |

The term was *frequent* — 146 and 93 prompts — while being **definitionally absent**: for
`GPU`, not one prompt in any of the three definition shells; for `人工智能`, one of three.
Being mentioned inside a story is not being defined, and under a character tokenizer
"the story mentions 人工智能" and "什么是人工智能" share no tokens at all. The last column is
the batch arriving, and it fills **exactly the four shells that read zero** — `什么是人工智能`,
`人工智能是什么`, `什么是GPU` and `GPU是什么` each go 0 → **21**.
*(Counts re-measured on the frozen `sft-qa5-r{24,28}.json`, not recalled — an earlier draft
of this paragraph quoted 84 and 104, which match no corpus at any revision.)*

### Merging rules this line added

Three gates now sit between a generated batch and the corpus. They exist because each was
skipped once and cost a round:

1. **Collision check before every merge** (same prompt, different answer). This caught
   **52 rows** in one pass (33 + 17 + 2 across three batches) — and a prompt with two
   different answers is *structurally unlearnable*, not merely noisy.
2. **`_merge_final.py`, not `_merge_all.py`.** The two differ exactly in whether a leading
   `答：` is stripped from the answer; the wrong one silently corrupted **15,145 answers
   (19.12%)** with a double prefix and had to be restored from backup.
3. **Reports do not live in `gen/`.** Every pipeline step globs `gen/*.txt`, so a
   `_check_*.report.txt` sitting beside its generator is *data* as far as the merge is
   concerned. Reports now go to `gen/_reports/`.

---

---

## 2026-10-12 — what the 336M arm actually settled

The 260M ladder had reached its ceiling (`r22L` 150/171) and the capacity hypothesis said a
bigger model would take the arithmetic back. It did not. The 336M BPE arm is **better on
every human-facing group and worse on the arithmetic ladders**, and the two scoring
conventions stored in the artifact rank it opposite ways.

### The two conventions, and why "XL is 14 points worse" was the wrong sentence

`summary.graded` is **171** and it *includes* both diagnostic arithmetic ladders
(arithmetic-by-level 104 + off-list arithmetic 10). `_score_exam.py`'s own total is **57**
and *excludes* them. 171 = 57 + 104 + 10. Both are kept in `exams.json` as `regrade_all`
and `regrade_main`, and `grade.py` prints both:

| arm | all groups `/171` | main only `/57` | `val_bpb` | recipe |
|---|---:|---:|---:|---|
| `r22L` (260M char) | **150** | 40 | 1.1338 | 11,900 steps |
| `r24b` (260M char) | 148 | 39 | 1.1338 | 11,900 steps |
| `r31b` (260M char) | 146 | 38 | 1.1338 | 14,000 steps |
| `xlv2` (336M BPE) | 140 | **49** | 1.0491 | lr 3e-5, 30,000 steps |
| `xlv1lr` (336M BPE) | 114 | 40 | 1.0491 | lr 3e-5, 11,900 steps |
| `xlv0` (336M BPE) | 58 | 21 | 1.0491 | lr 1e-5, 11,900 steps |
| `xlbase` (336M, no SFT) | 4 | 4 | 1.0491 | — |
| `base` (260M, no SFT) | 5 | 5 | 1.1338 | — |

**The 336M arm loses by 10 on one convention and wins by 9 on the other.** Everything below
follows from that, and `grade.py` deliberately refuses to pick one for you.

### What was falsified

* **Capacity.** `xlv2`'s final loss is **0.1721 nats/token = 0.0495 nats/byte**
  (÷3.48 bytes/token under BPE); the char arm's 0.1831 nats/char = **0.061 nats/byte**.
  The 336M model fits the training objective **better** than the char arm and still scores
  14 lower on the graded arithmetic ladder. Not capacity, and not undertraining.
* **"Share reallocation is the lever."** `r31b` reallocated corpus share at the *same*
  epoch as `r29b` (2.311 vs 2.317) and moved the total **145 → 146 (+1)**, leaving
  division-by-level at **4/8** unchanged. The lever that works is **steps** (`r28b` → `r29b`,
  11,900 → 14,000 steps, 136 → 145 = **+9**), not share.
* **The arithmetic shortfall is not uniform.** It is concentrated: L5 三位+三位 2/8,
  L13 三位−三位 4/8, L9 除法 3/8, off-list 5/10 (the char arm has 8/8, 8/8, 6/8, 9/10).
  Every short-level ladder (L4/L7/L8/L11/L12) recovered to **8/8**.

**The surviving hypothesis is the tokenizer, and it is untested.** Column addition in this
corpus is aligned character by character; BPE tokens span ~1.16 characters. That is a
reason to be careful with the `/171` column, **not** a result.

### The primary-school benchmark — a block that is pure data absence

176 items: **21 taught verbatim in the corpus** (controls) + 155 held out.

| group | `r24b` | `r31b` | `xlv2` | controls |
|---|---:|---:|---:|---:|
| English | 0/48 | 0/48 | 0/48 | 0 |
| Chinese language arts | 1/23 | 1/23 | 1/23 | 0 |
| Science | 6/15 | 7/15 | 9/15 | 5/5 |
| Geography | 2/11 | 4/11 | 5/11 | 9/9 |
| Everyday life | 6/15 | 4/15 | 7/15 | 0 |
| Biology | 1/13 | 3/13 | 4/13 | 2/2 |
| History | 1/13 | 3/13 | 2/13 | 2/2 |
| Health | 1/10 | 1/10 | 2/10 | 0 |
| Math concepts | 3/7 | 3/7 | 2/7 | 3/3 |
| **total** | **21/155** | **26/155** | **32/155** | **21/21** |

Two readings, in this order:

1. **Controls first.** 19–21 of the 21 taught items are answered. The ruler and the
   checkpoint loading work; the low scores are real scores, not a measurement fault.
   `grade.py` asserts ≥15/21 per arm for exactly this reason.
2. **Then English.** **0/48, identical across a char and a BPE model.** Two completely
   different tokenizations, the same score to the item. That rules out capacity and rules
   out the tokenizer: the knowledge is simply **not in the corpus**. The failure shape is
   uniform — `苹果用英语怎么说？` → `'用方言。'`, `banana` → `'用法语写。'`,
   `apple 是什么意思？` → `'清华计算机系的自称…'`. The model has no concept of a foreign
   language. A corpus survey agrees: `英语` 145 / `英文` 206 occurrences, but `translate`
   **0** and `hello` **0**.

### `v3`: the same recipe, four gap-filling batches

Recipe identical to `xlv2` (lr 3e-5, 30,000 steps, batch 32, bf16, same init). Corpus
164,779 → **208,454** weighted rows. Four batches, each **×10**:

| batch | rows | content |
|---|---:|---|
| `engword` | 150 | 75 English word pairs, both directions, 4 shells |
| `commonknow` | 196 | history / health / biology / geography, ≥2 shells per fact |
| `poem` | 158 | poem continuation, authorship, idioms |
| `personafact` | 60 | 陈深 facts — **卫衣 = 灰色** (user canon) |

**The ×10 is arithmetic, not taste.** `v2` draws 30,000 × 32 = 960,000 rows over
N = 208,454, so each row is seen `10 × 960000/208454 ≈ 46` times. The measured frequency
step is at **20** (≲19 exposures → 13–53% recall; ≥20 → 67–80%), so 46 sits safely above it.
Cost: 564 rows × 10 = 5,640 weighted rows = **2.71% of N**.

**Verdict line.** English ≥ 20/48 *and* language arts ≥ 10/23 ⇒ the loop "measure the gap →
teach same-distribution different instances → score comes back" holds. Still near 0/48 ⇒
the missing thing is a **format/register**, not knowledge (the model has no notion of "a
foreign language"), which needs a different fix and is the more interesting negative result.
The diagnostic arithmetic ladders must **not** drop: 2.71% new corpus is a dilution move,
and if it costs score there, the share was bought too dear.

> ⚠️ **The 155 held-out items are consumed by this run.** A score on *this* set is a
> **post-training reading** that answers "did the gap close", and is **not** evidence of
> generalisation. Claiming generalisation requires a freshly drawn, never-taught exam
> (`school_exam2.jsonl`, in progress).

### Provenance: the numbers are checkable from the repository now

This line's weakest point — the review said so outright — was that its numbers lived only on
a rented A800 and in a local status file. They no longer do:

```
research/results/persona-line/
  exams.json      922,562 B — 300 questions once, plus every arm's raw output per question
  school_exam.jsonl  the 176 items with `must` and the `ctrl` flag
  grade.py         re-derives every score; standard library only; ~1 second
  STATUS.md        the full round-by-round hand-off log
  producers/       the eval driver, scorer, school ruler, distiller, corpus pipeline
  README.md        how to read it, including the two-convention warning
```

`tests/test_persona_line_artifacts.py` executes `grade.py` and checks the directory is
actually visible to `git`. The allowlist test walks only direct children of
`research/results/`, so this subdirectory **bypassed it entirely** — it could have been
"in the repo" while not a single byte was committed.

Two honesty notes on the artifact itself:

* `exams.json` contains **8 escaped `\ufffd`**. Those are real: the model emitted
  undecodable bytes and the harness recorded them with `errors="replace"`. They are stored
  as JSON escapes rather than raw U+FFFD so the repository's encoding guard (which reads a
  raw U+FFFD as write corruption) stays meaningful — a JSON reader gets the identical value.
* **`_check_collisions.py` over-reports.** It strips both `\n答：` and `\n续写：` before
  comparing, collapsing two different *channels* into one key; `cont_decor_120.txt` was
  therefore reported as 100 conflicts when it has none. `_check_collisions2.py` is
  channel-aware. The bug is conservative (it over-reports, never under-reports), but the
  109 "one prompt, two answers" figure it printed was never real: the true count for this
  round's four batches is **0**, both against the rest of the corpus and internally.
