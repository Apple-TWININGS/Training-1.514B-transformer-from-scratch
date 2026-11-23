## The post-training panel, and why `mc_acc` on DPO is not evidence

A four-stage panel (base → continued pretraining → SFT → DPO) exists and was re-run with a
fixed MCQ metric. It is **evaluation only — no retraining**, so every stage's `val_bpb` is
reproduced exactly; more on that below. Generated output lives in
`research/results/posttrain-mc.md`; do not hand-copy from it.

**The headline is a trap, and it is disarmed in the same file.** DPO scores highest on
`mc_acc` (**0.92** vs base 0.79) — and that number is **contaminated**:
`to_dpo()` builds its preference pairs with `chosen = the true answer / rejected = another
sample's true answer / similar length, tolerance 3`, and `to_multiple_choice()` builds its
distractors with **the same recipe** (tolerance 4×n pool). So part of DPO's `mc_acc` is
measuring **the very objective it was trained on**, not independent knowledge.

- **base / CPT / SFT were never trained on that recipe, so they are the clean control** —
  and pairwise paired McNemar between them is **not significant anywhere**
  (0.79 / 0.74 / 0.75, all p > 0.26).
- **Therefore "CPT buys knowledge" still has no supporting evidence.** Do not write it up
  as a gain.

Two things this panel did produce:

- **A provenance scan, not a declaration.** The probe text was searched for verbatim in
  every training stream: `wiki` val 100/100 (where it should be), `wiki` train 4/100,
  `wiki` train's first 2M tokens (the SFT/DPO preference-pair source) **0/100**,
  `md-mix` train (the CPT corpus) 3/100. Dropping the 7 strict-match items leaves 93 and
  **does not change the ordering** (`dpo > base > sft > cpt`).
- **A hard cross-check on the corpus pipeline.** The new and old panels give **bit-identical
  `val_bpb`** (base `1.409889962552841` both times). `val_bpb` is computed directly from the
  validation token stream, so this proves **both panels read an identical token stream** —
  i.e. the tokenized corpus behind the panel was not altered between the two runs, and the
  tooling change that produced `mc_acc` did not perturb evaluation. Note its scope: this is
  consistency with finding #9's "prose is unaffected", not a substitute for it. The direct
  evidence for that is the byte-level `+0.00%` measurement on prose.
  (wiki token counts: train **323,286,661** / val **7,051,289**, `uint16`.)

Pre-fix readings, kept for contrast: `format_instruct` base 0.01 / CPT 0.01 / SFT **0.56** /
DPO 0.16; `cloze_exact` **0.00 on all four** — now confirmed to be a **floor effect from a
too-strict metric**, not four models scoring zero; `repeated` 0.47 / 0.56 / 0.73 / 0.50;
`val_bpb` 1.4099 / 1.6040 / 2.0128 / 2.7948.

---
