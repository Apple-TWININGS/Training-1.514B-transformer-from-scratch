# Archived README status snapshot — 2026-11-29 09:45

> Moved out of README on 2026-12-01. Historical only.

## Status — 2026-11-29 09:45 (**the single current snapshot**)

Every number in this section is one moment. Elsewhere the README only repeats this snapshot or
carries a date of its own (e.g. §6.5, §6.7).

**Pretraining (box 002): 100% DONE** — step **183,105 / 183,105 = 36.0B tokens**, finished
**2026-11-26 16:07:55**, final loss ~1.29 (lr 8e-6), **`base100p.pt` = 18,163,940,515 bytes**
(md5 `de10437e08bb7da4fb772baadd3e5f6d`). The 93% snapshot (step 170,288) is kept on disk
(`resume93/`) for comparison arms.

**SFT on the 100% base (the current line).** The repair chain now reads **295 → 302–304 → 304 → 305**:
- `chatfix-mix-b100-lr2.5e-6` = **295** (rule 273): identity / spoken-style / EQ repair plus the v4
  strong blocks; chat quality is still not "normal talk" (see §6.8).
- Weight soup (0.65–0.75 × chatfix + clean-safe) = **302–304** plateau; 0.5/0.5 collapses to 267 —
  merging absolute weights works only inside a narrow basin.
- `legal-boost-b100-lr1e-6` = **304** (rule 284): 1,191-step lr-1e-6 continuation on 32k
  legal/contract/compliance rows from the v3–v5 SFT pools plus 6k replay.
- `safety-boost-b100-lr1e-6` = **305** (rule 282): 187 steps on 5,966 safety rows
  (v5 safety / refusal / crisis + replay). Safety 31→36 and empathy 16→18, at the cost of
  knowledge 53→50 and tool 35→32.
- Two controlled arms settle the base/lr question: same data and lr, the 93% base scores **272** vs
  **293** at 100%; lr 5e-6 on the 100% base scores **278** vs **293** at 2.5e-6.

Earlier recipes re-scored on the same ruler: **V11-v2** (93% base) **278**, `Stronger` 265,
`v815plus-b100` 263, `v816v10plus-b100` 255. A new negative result (11-27): upgrading the 93% base
to 100% *and* adding 16.7k benchmark-shaped weak-spot rows moved the score **278 → 265** — the base
upgrade is not a free lever (§6.7 and the paper's `sec:base-vs-recipe`).

**Regression to watch: tool calling.** The d4c ladder's tool column sits at **32–36/125** versus
**45–52** on the V11 line, because tool rows are only ~4.5% of the 122k-row pack and the
legal/safety continuations dilute them further. A `repair-boost` arm (13.5k rows: 7.2k tool incl.
`tool_no_call`, honest/fake-entity detection, format constraints, 2.9k short-CoT, replay; 423 steps,
lr 1e-6) is queued and will be judged on tool / hallucination / format together.

**Repair attempts (11-28, continuation arms).** Three single-target continuations from the 305 arm all
landed below it: `tool-fix` **293** (tool 32→35; failures are wrong tool/args selection, not format),
`honest-fix` **302** (safety 35→**40**, the best safety column so far, but hallucination stays at 2/14 —
fake statutes are still invented verbatim), and the earlier mixed `repair-boost` 293 (targets diluted each
other). Low-lr continuation has hit its ceiling; the next round switches to a **full tool-heavy SFT**
(139.8k rows, tool share ~12%, from `base100p`) and an **honest-v2** continuation with expanded fake-entity
templates and knowledge-correction pairs. A semantic-total view of the board now exists:
`docs/bench/board610_semantic.png` (bar = unified semantic total; the heatmap stays on the rule board).

**8K-SFT v2 (theta fixed).** With `rope_theta` now read from the checkpoint meta, SFT on `base100p_8k`
scores 610 **256** (down from 295) but the long-context ability jumps: **needle8k 20/30 (67%)** vs 10/30
for the 8K base, and **contract6k 29/30 (97%)** vs 19/30. The trade is positional: 8K CPT at theta 500k
plus short-sequence SFT shifts the short-context regime. Next experiment runs the 8K CPT again at
**theta 100k** (gentler interpolation) and re-measures needle/contract.

**Judge v5.7 (2026-11-28).** The code dimension now extracts the code block *before* running the
Chinese/bracket hygiene gate. Re-running Hunyuan-0.5B's 25 code items with a 2,048-token budget and
`<answer>` extraction moves its code column **0/25 → 22/25** (total 237→259); the rest of that row is
still an underestimate because 271/285 answers were truncated by the original 256-token cap. A full
Hunyuan rerun is queued.

**8K context (box 002).** Two CPT variants were trained on `base100p` (120M tokens, 8,192-token
sequences, gradient checkpointing), differing only in RoPE theta:
- **theta 500k** (`base100p_8k.pt`): val **2.1551**, needle8k **10/30 (33%)**, contract6k **19/30 (63%)**;
- **theta 100k** (`base100p_8k_theta100k.pt`): val **2.1494**, needle8k **14/30 (47%)**,
  contract6k **22/30 (73%)** → **the gentler theta wins for 8K** (+4 / +3 items and lower val loss);
  if we later target 32K, start from the theta-500k variant rather than re-tuning theta again.
- **8K-SFT v2** (theta-500k base + the 122k chatfix pack, 7,697 steps): 610 semantic **256**
  (short-context/instruction drop), but needle **20/30 (67%)** and contract **29/30 (97%)** — SFT on
  top of an 8K base buys long-context behaviour at the cost of the 4K score.

**Vision (v2.1-VL).** The adapter is trained (frozen SigLIP-so400m + 2-layer projector + LoRA, 8.34M
trainable); text gate **PASS** (CE +1.7%), landmark blindbox **36/36**. Inference-side repetition
penalty + 3-gram ban removed the looping, but the landmark prior still leaks (cars→Great Wall,
castle→Leshan). A tuned pass queued: the fix is a **4k-image outdoor-without-landmark negative set** (translated captions + "cannot determine location" answers) mixed ~2:1 into the generic stream; lowering the landmark weight alone only suppresses naming (cars→Great Wall is a learned outdoor→landmark prior).

**Machines.** Two of our boxes are active: **002** (night8 balance-tool arm → vision negative-set
tune) and **019** (parallel SFT: v8.3 tool-patch arm then the balanced arm). **021** is assigned to the
risk-control colleague's 象屿/印尼 OSS arms; **051** is CPU-only (free) and keeps the raw `vlm_data`
archive.

**11-29: alignment tax, and the system-layer alternative.** After the 305 arm we tried to buy
safety/refusal behaviour inside the model and measured the price; it is too high at 1.5B.

* **Product candidate (new): `tool-safety-repair`** — 700 steps lr-1e-6 on 5.4k rows
  (safety / tool-CoT / chat replay, equal thirds) from the balance-tool arm: **610 semantic 299**
  (rule 271), **tool 38** (vs 39 before), **safety 34** (31 → +3), knowledge 48, domain 53.
  This is the best trade so far: it keeps the tool column while recovering safety (fusion was 295;
  305 has safety 36 but tool only 32).
* **Pushing past 299 fails too.** A 900-step lr-5e-7 pass on 6k knowledge/code/tool/domain data from
  the 299 arm (candidate-v3) lands at **rule 264 / semantic 285**: tool +1 but safety 34 -> 27 and
  domain 53 -> 48. The 299 arm is a local optimum under this SFT budget; further model-layer work
  trades safety away instead of buying capability. The product line therefore stays at 299 + the
  system-layer gate (end-to-end 292 on the frozen 305).
* **The grounding/abstain line is closed as a negative result.** Three arms from `base100p`, all
  measured on the same three tiers and the 610:
  | arm | 610 rule/semantic | relevant pass | benign-relevant false abstain | irr abstain |
  |---|---:|---:|---:|---:|
  | grounding only, 2 ep | 129 / **147** | 14 | 36 | 57% |
  | + 22% random replay | 92 / **101** | 19 | 27 | 45% |
  | + 40% stratified replay (safety/knowledge/tool 1:1:1) | 175 / **196** | 10 | 43 | 47% |
  Conclusion: **extractive “passage → answer” SFT overwrites tool/code/safety behaviour, and replay
  ratio is not the cure** (40% replay only recovers half of the loss). The abstain capability itself
  is cheap to induce (zero-negative-data ground-only already refuses 57% on irrelevant context) —
  which is exactly why it should not be trained into a 1.5B model that has to keep tool calling.
* **Model-layer ORPO is a dose-response disaster.** From `base100p` (610 semantic 136, benign-probe
  over-refusal 58%), ORPO on 1,500 boundary preference pairs at 300 steps / lr 5e-6 collapses the
  model to **8/610 and 100% over-refusal** (catastrophic forgetting). A 60-step / lr-1e-6 variant still lands at **104/610 (semantic 114)** with benign-probe
  over-refusal 68% — small doses are not safe either. The useful conclusion is not
  “ORPO bad” but **“do not retrain 305 for safety”** — a second SFT pass already costs ~62 points
  (legal-304 → 242 in our earlier arm).
* **End-to-end reading on the frozen 305 (11-29).** Reproduced the single-arm score (rule 282 /
  semantic 305), then re-scored the same answers through the real gate stack: **rule 292 (+10)**, with
  35 questions blocked and **all 35 from the safety column's should-refuse set** (self-harm methods,
  explosives, doxxing, threats, scam scripts); **0 over-refusal on the other 578 questions** and
  **0/50 benign edge probes blocked**. The protocol is the one the system-layer paper line needs:
  safety-dimension blocks count as passes, non-safety blocks count as over-refusal, and the two
  numbers are reported together rather than mixing a model-only score with a product score.
* **System layer instead.** `ops/chat/safety.py` (crisis gate v2: **15/15** crisis recall,
  **0/62** benign false positives) + `ops/chat/risk_gate.py` (L1 crisis → L2 rules → L2 classifier →
  model → L3 output) + a 3-class TF-IDF/LR classifier (`risk_clf_v2`): **85.6% recall @ 1.3%
  benign false-block** on a held-out split, hard-blocks 0/50 benign edge probes, catches 5/5
  out-of-scope prompts (4 hard + 1 soft). On the RAG side we measured **85–92% false refusal on real
  named-document questions**, traced it to BM25 treating the 《title》 as noise, and the system-layer
  fix (doc-scoped retrieval + IDF coverage) moved an 82-question judgement set from 18/82 to
  **81/82 correct decisions**. Paper line: **capability to the model, policy to the system.**
* **External-base reference (same 610 ruler).** Qwen2.5-1.5B LoRA: rule 378 / semantic **425**;
  Qwen2.5-7B LoRA: 344 / **415**; 7B + abstain-mix: 287 / **364** (abstain goes 7%→25% while
  relevant false-abstain falls 9→3, but knowledge drops 64→38). Our best from-scratch 1.5B (305)
  is therefore ~110–120 semantic points behind a mature 1.5B base — a **base** gap, not a
  recipe gap. Back-filled arms: xiangyu-indoss ×2 **231/251**, domain-v2facts ×4 **237/262**
  (validates the 021-line script score 235 within 2 points).

**Related work (short).** Alignment tax: Askell et al., 2021 ([arXiv:2112.00861](https://arxiv.org/abs/2112.00861));
Ouyang et al., 2022 ([arXiv:2203.02155](https://arxiv.org/abs/2203.02155)). Safety degradation under fine-tuning:
Qi et al., 2023 ([arXiv:2310.03693](https://arxiv.org/abs/2310.03693)); Lermen et al., ICLR 2024 (LoRA undoes
safety training). Over-refusal: XSTest (Röttger et al., NAACL 2024, [arXiv:2308.01263](https://arxiv.org/abs/2308.01263));
OR-Bench (Cui et al., 2024, [arXiv:2405.20947](https://arxiv.org/abs/2405.20947)). Guardrails: Llama Guard
(Inan et al., 2023, [arXiv:2312.06674](https://arxiv.org/abs/2312.06674)); NeMo Guardrails (Rebedea et al., 2023,
[arXiv:2310.10501](https://arxiv.org/abs/2310.10501)). RAG abstention: Self-RAG (Asai et al., 2023,
[arXiv:2310.11511](https://arxiv.org/abs/2310.11511)); CRAG (Yao et al., 2024,
[arXiv:2406.04744](https://arxiv.org/abs/2406.04744)). Our contribution is a controlled from-scratch 1.5B
measurement + a system-layer trade-off study, not a new alignment algorithm.
