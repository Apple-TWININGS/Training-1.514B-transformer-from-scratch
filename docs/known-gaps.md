## Known gaps before submission

### Next action: three measurements, all cheap — do these before anything else

> ### The null probe ran on a single pairing seed. That is now closed — here is what replaced it.
>
> The A/B assignment of the null probe was **one fixed coin-flip sequence**, shared by every
> tokenizer and every training seed, so the measured zero-point offset was a **single
> realization, not an expectation** — which is precisely why it came out consistent to four
> decimal places across six tokenizers. That consistency was not precision; it was the same
> draw being measured six times. Independent pairings are now placed into the same probe
> suite (`probe_null_reps`), so one training run yields R offset estimates. **Measured:
> both corpora are indistinguishable from zero** (finding #3). The cost was
> ~70 min of A800 ≈ ¥8 across both corpora, with replication 0 bit-identical to the
> existing `null_a`/`null_b` so it stayed comparable to every result already collected.
>
> Concretely, the observed −0.180 on `md-mix` had the same magnitude as the sampling
> standard error of a 32-pair coin flip, so **the data as it stood could not distinguish
> "systematic bias" from "one 1σ draw"**. The audit layer can say the offset behaves like
> a constant shift *within* a realization (so ρ survives); it cannot say the *number* is
> worth quoting — and with 8 pairings measured, it still cannot. **Do not quote it as a
> correction.**

**The three actions that replaced it** — ⚠️ **two of the three are now done; the list of
real outstanding work lives in [CURRENT STATE](#current-state) (d), not here.**

| # | Action | State |
|---|---|---|
| 1 | **Re-measure finding #10's code-domain reversal with the fixed `normalize()`.** The 0.8% reversal sits *only* in the un-normalised raw-code column — the column the indent bug was eating. Until it is re-measured it is an artifact candidate, not a property of the code domain. | ❌ **still open** — CPU-only, minutes. The one true blocker. |
| 2 | **Run the notes probe through base / CPT / SFT / DPO.** | ✅ **done, and widened to five tiers** (`cpt_new` added). Artifacts: `research/results/notes-probe-eval.json` + `notes-probe-mc.md`. ✅ Committed with its producers on 2026-10-05 — see CURRENT STATE (d) 6 for the two residual gaps. |
| 3 | ~~When the queued CPT finishes, check its first loss (≈2.8, not 6.98) and its repetition rate.~~ | ✅ **the CPT ran** (376 steps, 2.00 epochs) and the check was performed — but ⚠️ **"≈ 2.8" was the wrong criterion** and is retired: classics-mix measured `first_loss = 4.4669`. See CURRENT STATE (c) 1. |

Also still open: the notes probe's own weaknesses (quoted answers not unique; code items
drawn from a single note; `code_fill`'s load-bearing verification covering 5/113), the
CPT corpus's **unusable val split** (its val split repeats training paragraphs), and the
five **retired criteria** in [CURRENT STATE](#current-state) (c) — any document that still
states them is out of date.

**Blocks the claim:**

- **The L tier exists, but at 3 seeds.** 18 runs (6 tokenizers × 3 seeds × 2.0B tokens)
  are done and the analysis is written (`research/results/pilot-l-analysis.md`), but the
  main experiment's seed budget is what the paper's numbers must come from. The L-tier
  ρ estimates below are computed over 6 tokenizers and 3 seeds — enough to decide
  "worth continuing", not enough to publish.
- **The reportable convention is the artefact-corrected one, and it has to be argued
  rather than assumed.** The raw-gap ρ spans 0.743 across four window grids and **changes
  sign**; subtracting the byte-density artefact brings both primary probes to the same
  sign on all four grids (free-combination −0.600/−0.886/−0.771/−0.771; fixed-collocation
  −0.371 four times). The choice is justified by resampling stability, not by which number
  looks better — but it is a choice, and it belongs in the paper's limitations.

**Weakens it:**

- **The multi-domain arm is at 6 seeds against the single-domain arm's 9**, and its
  variance is much larger (σ 0.0728 vs 0.0090 on the same tokenizer). It is no longer an
  apples-to-oranges comparison, but the asymmetry must be stated.
- **Character balance is not document balance.** `md-mix` gives every domain 12.5% of the
  text, which means `finance` contributes 301 documents and `law` 15,198. Equal text
  volume is the right choice for equal training influence, but within-domain diversity is
  correspondingly uneven and must be stated as a limitation, not glossed as "balanced".
- **An unexplained train/val relationship on the single-domain corpus.** See protocol
  rule 4.
- **`math` is missing from `md-mix`.** The mirror's transfer for that domain collapsed
  (~1 MB/min). At 8 MB it would have been 0.25% of the corpus; arXiv text is covered by
  the `paper` domain. A known, recorded gap — not a silent one.
- **The entropy source of the BLT-style arm is an order-2 byte n-gram, not a transformer**
  (see below).

**Still missing for the main experiment:**

- Learning-rate grid, both parameter-matching conventions (non-embedding vs total), and an
  extra scale point.
- **A stronger entropy source for the `entropybpe` arm.** It uses a deterministic order-2
  byte n-gram rather than BLT's byte-level transformer, for two hard reasons: the entropy
  source must not be one of the compared models, and patching has to be reproducible
  offline with no GPU. Because θ is calibrated to a target mean patch length, the arm's
  *granularity* is controlled, so what it tests is **where the boundaries fall** — not
  BLT's modelling quality. Swapping in a small trained byte LM means replacing one
  `entropy_fn`; the algorithm and the entropy source are kept separate on purpose.
- Target venue: **COLM** (controlled training studies and methodological results),
  with ARR → ACL/EMNLP as the long-form path.

**Delivered, and how to check it:** the two modern baselines reviewers ask for are in
(`data/subchar.py`, `data/entropybpe.py`), wired into the spec parser, costed in
`research/budgets`, run at S tier on the real corpus, and reported as Table 14 of
`paper/tables.md`. The two arms shared with the main S arm reproduce it to **+0.0052**
(`char`) and **+0.0043** (`bpe-16000`) from a separate batch of runs — the evidence that
the whole chain, from tokenization to probe evaluation, is reproducible.

---

---

## The outstanding blockers, in full

Moved out of the README so the front page stays readable. This is the long form of
`CURRENT STATE` (d); the table there is the index into this.


1. **finding #10's code-domain fertility reversal must be re-measured after the
   `normalize()` fix** — it lives *only* in the un-normalised raw-code column, the column
   the indent bug was eating. Until re-measured it is an artifact candidate, not a property
   of the code domain. **This is the only true blocker, and it is CPU-only and takes
   minutes** (`docs/runbook-pilot.md` §1.8).
2. **L-tier seed hardening, 3 → 5 (or 8) seeds.** The arm is prepared:
   `research/sweeps/pilot-l-s2.yaml` (`--seeds 3,4`), which differs from `pilot-l.yaml` in
   exactly one field — it also saves checkpoints for seeds 0/3/4, because the deliverable
   is **per-item prediction vectors**, not a tighter σ. Cost at 3.243241 card-hours/run
   (`research.budget.load_stages()['pilot-l'].gpu_hours_per_run`):
   **2 extra seeds = 12 runs = 38.9 card-hours ≈ 1.6 days single-card ≈ ¥218**;
   **5 extra seeds = 30 runs = 97.3 card-hours ≈ 4.1 days single-card ≈ ¥544.**
3. **The churn decomposition** — today's churn numbers mix *tokenizer* and *seed*
   differences and cannot be separated with the artifacts on hand, because only one seed's
   weights per variant were kept. Item 2 fixes exactly that; nothing else does.
4. ~~**The position-loss ruler.**~~ → ✅ **Done and committed 2026-10-05** — moved into
   the "already done" list in (b); kept numbered here so the cross-references in this
   section stay valid.
5. ~~**`paper/draft-v0.md` needs a dedicated revision pass, with one specific stale row.**~~
   → ✅ **Closed 2026-10-29 by retiring the draft instead of revising it.** The stale row was
   real: its S/M/L table still said `` Seeds per tokenizer | 3 (n = 9 per tokenizer…) `` and
   `` Runs | 54 (3 arms) ``, while the merged S-tier arm is **120 runs / 20 per variant**
   (`pilot-s` 18 + `s2` 18 + `s3` 18 + `s4` 66 = 120, counted from the JSONL); it also still
   stated two retired criteria as working guards (§3's "`overfit_gap` / `val_bpb_rising` flag
   the signature", retired criterion 3, and §6's pre-fix `format_instruct` row, criterion 5).
   The draft (1316 lines / 82,711 chars) was **S-tier only, by its own header**, and
   `paper/paper.tex` is the live paper (pdflatex ×2 = 20 pages, 0 errors). Keeping a second,
   unmaintained prose copy of the same numbers is exactly how the three past incidents
   happened, so the draft was deleted rather than patched; `tests/test_draft_claims.py` stays
   in the tree behind a `skipif(not DRAFT.is_file())` guard and is skipped, and the table
   numbers keep their machine-checked guard in `tests/test_summary_tables.py`.
6. ✅ **`tests/test_gitignore_tracks_results.py` is green (verified 2026-10-05), and every
   artifact it named is committed together with its producer.** The five names it printed
   were `research/results/notes-probe-eval.json`, `notes-probe-prior.json`,
   `notes-probe-mc.json`, `notes-probe-mc.md` (allowlist + producers
   `research/notes_probe_eval.py`, `research/notes_probe_prior.py`) and
   `k12-mix-corpus.json` (allowlist + producer `data/k12.py`); `lr-probe.json` had already
   been allowlisted earlier, so the fifth name had shifted to the K-12 report. The fix was
   exactly the rule stated here — **artifact + producer + allowlist committed together, by
   the main coordinator**, never piecemeal. The post-training reports that back `first_loss`
   (see (c) 1) went in the same way.
   ⚠️ **Two residual gaps that only a GPU re-run / a fetch can close** (neither is an
   allowlist problem, so the test cannot see them):
   `notes-probe-eval.json` was written ~90 s *before* its producer, so it lacks the
   `reserved*` / `by_source_code` bookkeeping the current driver reads with `.get(...)`;
   **regenerating `notes-probe-mc.md` from it today would print a false "code subset is
   empty" line** (`kind_sizes` in the same file says the code subset has 56 items), so the
   committed `.md` is deliberately the older render. And `data/sources.py`'s
   "1250 books / 26.5 GB, 173 selected / 3.12 GB" for the textbook source has **no artifact
   in the repo** (the extract output stayed on the training machine) — only the 11 subjects
   and the corpus report are checkable here.
7. **`pytest tests/ -q` is green as of 2026-10-05 — but the failure *count* is still not a
   property of the code, it is a property of what else is lying in the working tree.** Read
   this before quoting any number from it.
   The encoding / console-UTF8 / comment-policy guards scan
   `git ls-files --cached --others --exclude-standard`, i.e. **every tracked file plus every
   untracked file that is not gitignored — anywhere in the repo.** That scope is deliberate
   (so a bad file cannot slip through before it is committed), but it means an agent's
   in-flight leftovers get scanned as if they were source. Measured on 2026-10-05, same
   commit, two different moments:
   - root-level scratch files only (`_scratch_*.py` / `.txt`, `_smoke/`, another agent's
     `.pytest_tmp_persona/`) → **27 failed / 1005 passed**;
   - additionally, another agent running pytest with **`--basetemp=.pytest_tmp_posloss`**
     *inside* the repo → **231 failed / 1028 passed**, of which ~200 are one directory of
     that agent's serialized test fixtures.
   **Zero failures trace to committed source** in either run. ⚠️ **The trap is contagious
   and self-inflicted too:** passing `--basetemp` a path inside the repo makes *every other*
   concurrent pytest's encoding guard read your fixtures — the same thing happened to this
   measurement's first attempt, via a `.pytest_tmp_cs/` that produced bogus
   `entropy.npz` / `model.safetensors` "not valid UTF-8" failures. **Put `--basetemp`
   outside the repo**, or run the suite on a clean checkout; and on a live working copy with
   concurrent agents, `0 failed` is not a usable gate.
   The green reading above was taken **with the working tree settled** (only one untracked
   file left, and it passes every guard) and `--basetemp` under `%TEMP%`: **0 failed /
   1099 passed**. ⚠️ **One of the two failures that run *did* have was real, not a draft**:
   the untracked `research/assemble_posttrain_reports.py` had a `main()` that never called
   `enable_utf8_output()` while printing `⚠️` — the guard caught it exactly as designed, and
   the "it's only a leftover" reflex would have shipped it (it is committed only *after*
   being fixed).
8. **`paper/tables.md` Table 17 is a second source of retired criterion 5, and this README
   sends readers to it.** The table is generated by `python -m research.posttrain_mc table`
   and prints `sft` `format_instruct = 0.5600` beside `repeated_instruct = 0.7300` with no
   note that **87.5% of the 0.56 is period repetition**. The same table also carries the
   pre-fix readings that §7.3 now retires. This is **not** fixed here because the fix
   belongs in the generator (a re-run rewrites all 425 lines of a file other tests verify),
   not in hand-editing the generated output. It is a gap, not a decision.
