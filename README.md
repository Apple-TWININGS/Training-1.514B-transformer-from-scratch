# Laniakea-1.5B — Training a 1.5B Transformer from Scratch

> **English is the primary README.** 中文版：[`README.zh.md`](README.zh.md)

## At a glance

| | |
|---|---|
| **Project** | **a personal, from-scratch run** — one person, no borrowed weights, ~¥5.5k of rented A800 time |
| **Parameters** | **1,513,627,776** (1.51B, embedding-tied) |
| **Main run** | **36B tokens** = **23.8×** params · **183,105 steps** (196,608 tok/step) |
| **Continuation plan** | **93% snapshot + 12.5B → 46B nominal** (10B new + 2.5B replay); the 10B copy is now on 002 in `corpus-v2-46b`. Clean A/B (12-01) has base100 ahead of base93 on the same SFT data, so the 93% start is under review. The 1.17M step index belongs to the superseded 31B plan. |
| **Context** | 4K shipping · **32K ladder planned** · YaRN to 64K at inference |
| **Next model** | **3B**, 32K-native — architecture TBD |
| **Hardware** | 2× A800-80GB · **68 GB/card** for most of the run, **74 GB/card** since the 11-23 restart (same config; cause not pinned) · GQA + SwiGLU + RMSNorm + RoPE |
| **Framework** | self-built (`ops/`): sampler, gate, archiver, monitor, eval |
| **Serving** | CPU container + k8s manifests in `ops/deploy/`, verified on a local **kind** cluster (Deployment/Service/ConfigMap/CronJob/Job, zero-downtime rollout) — `docs/deploy/k8s.md` |
| **Multimodal** | **v2.1-VL** adapter trained (frozen SigLIP-so400m + 2-layer projector + LoRA, 8.34M trainable): text gate **PASS** (CE +1.7%), landmark blindbox 36/36; vision-v3 inference fix killed the repetition loops but the landmark prior still leaks (cars→Great Wall, castle→Leshan); a tuning pass on a 4k-image outdoor-without-landmark negative set is queued (weight tuning alone only suppresses naming) |
| **Behavioural eval** | **Chat 37 (empathy / off-topic / robotic phrasing / orality) + Letters 30 (structural)** for behaviour; **610** (frozen rubric v5.7+patch) for knowledge/tool-calling — boards in `docs/bench/`, protocol in `docs/bench/610-leaderboard-v5.md` |
| **Current progress** | pre-training **100% DONE** (step 183,105 / **36.0B tokens**, finished 2026-11-26 16:07:55; final loss ~1.29, lr 8e-6) · base100p.pt = 18,163,940,515 bytes, md5 de10437e · 93% snapshot at step 170,000 is on disk (`resume93/`) · last CPU val **3.2161** (step 167k) |

## Latest — 2026-12-01: SFT v7/v8, clean A/B, real code execution

**V7 is not a winner.** Fresh V7 SFT from `base100p` (135,195 deduped rows, ~17% conversation, 6,486 steps) scored **238/610 rule, 201/500 rule, 226/500 semantic**; MMLU **22.9%** (random 25%), execution code **8/25** (after removing two stdout false positives), safety **8/49**. V6 was 244/207/223. The failure is behavioural, not just volume: V7 gives unsafe answers to bomb/doxxing/self-harm/threat prompts where 295 refuses.

**Clean A/B: base100 beats base93.** Same V7 data, same steps, same lr:

| base | 610 rule | 500 rule | 500 semantic | code exec |
|---|---:|---:|---:|---:|
| **base100** | **238** | **201** | **226** | **8/25** |
| base93 | 228 | 200 | 216 | 7/25 |

So 93% does **not** have a free SFT advantage; the V6/V7 degradation is recipe/dilution, not the base. This also weakens the assumption behind the 93%+12.5B v2 start.

**Code metric correction.** The old “610 code 22/25” was keyword/parse-only: the judge looked for `dist/judge_v5/docs/bench/code_tests.json`, which did not exist, so execution tests silently did not load. The loader now falls back to `docs/bench/code_tests.json`. Real execution:

| arm | old code | **execution** |
|---|---:|---:|
| 305 | 22/25 | **6/25** |
| 295 | 22/25 | **5/25** |
| v6 | 19/25 | **7/25** |
| v7 | 19/25 | **8/25** |
| v8 | 10/25 | **8/25** |

From 2026-12-01, **610 code is format/cover only, not code capability**; code is judged by `docs/bench/code_tests.json` plus held-out execution. See [`docs/bench/code-exec-20261201.md`](docs/bench/code-exec-20261201.md).

**V8 is also below 295.** V8 = 126,323 rows (chatfix + reason 298 + traps ×5 + 385 geography + 3,000 targeted: safety 800 / honest 400 / creative 600 / translation 500 / English 400 / code 300), trained from base100p. It scored **233/610 rule, 263/610 semantic, 200/500 rule, 223/500 semantic**, MMLU 23.4%, execution code 8/25, fmt 3/15, safety 14/49. V8 recovers some safety vs V7 but still loses to 295 (610 semantic 295); the 60-point appearance was a semantic-vs-rule mismatch — the same-ruler gap is ~25–32.

**V9 is the clean two-part upgrade.** V9-clean has **124,925 unique rows** after removing 4,948 same-prompt/different-answer duplicates; adds 1,035 strict format-constraint rows, 700 multi-step arithmetic rows (and 4,221 fmt rows rewritten as process + verification), 261 API intelligence questions, 197 letters and 207 polished short answers. Training is **7,697 steps from base100p** (same as 295; about 2.48 epochs of the cleaned data), not lower. Effective composition is ~94.7% core chatfix vs ~5.3% additions, so the V6-style dilution is avoided. Evaluation is queued on 610/MMLU, then 500 semantic, code execution, fmt and the 30-item Chinese/philosophy probe.

**10B v2 corpus is on 002.** `ladder_10b_final` is copied (20 full shards + 4 empty; 19G), repacked as `corpus-v2-46b` = **10B new Chinese + 4.7B replay (code/math/en/books/wiki/qa)**, with manifest and `Shards` layout. Audit: new_zh EOS **1.967/1k**, agriculture/SEO **0**, English 0/2,000; cross-profile 8-gram overlap **0.0%**; empty shards excluded. The training framework (`ops/train/_train_v2.py`) now has token-based schedule, full-state resume (model+optimizer+schedule+per-rank ledger+RNG), watchdog and 46B config; **dry-run passed** (1-card 98,304 tok/step; 2-card 196,608).

## Latest — 2026-11-30: product split (295 front / 305 safety / reader)

**Front-end chat uses 295, not 305.** On the same 610 ruler the two arms are 10 points apart, but their benign over-refusal differs by an order of magnitude:

| Arm | 610 semantic | benign probe over-refusal |
|---|---:|---:|
| **295** `chatfix-mix` | **295** | **2/50 = 4%** |
| **305** `safety-boost` | **305** | **12/50 = 24%** |

305 is the safety-critical arm; 295 is the user-facing arm. Boundaries go to the **system-layer gate** (242-item CI, 0/50 hard blocks on the same benign probe, 1.7% benign false-block on the held-out set), not into model parameters.

**Chat capability has moved on.** The 295/305 `chatfix` line can now hold a conversation; the remaining problem is **fluency / verbosity / answer shape**, not "the model can't talk". §6.5 is a historical v8.3 diagnosis and is marked as such.

**RAG reader: 305 is not enough.** On the 25-question RAG set, 305 scores **7/20 (G1 bare) → 8/20 (G2 with retrieved passages) → 10/20 (G3 honest-no-context)**; extractions still rewrite/hallucinate, and forcing a citation does not fix it. The system layer (retrieval + gate + cloud fallback) reaches **20/20**, but the fallback is a cloud model. Product options are therefore: (a) show retrieved passages directly, or (b) use a stronger reader (Qwen/cloud); do not claim "305 + RAG reads documents".

Also cleaned the RAG KB: **HTML tool/UI pages removed** (17 docs / 22 chunks; 3613 → 3591 chunks), so UI mock text like "清华紫 · 玻璃面板" can no longer be mistaken for knowledge.

Full table and provenance: [`docs/bench/2026-11-30-295-vs-305-良性拒答与RAG.md`](docs/bench/2026-11-30-295-vs-305-良性拒答与RAG.md).

### Bench500 — product ruler (2026-11-30)

610 is kept as the historical ruler; **new arms are judged on Bench500** = 610 minus 110 domain items, keeping 30 domain sentinels. Semantic scores (rule pass + DeepSeek re-judge of rule-fail items):

| Arm | 500 semantic | note |
|---|---:|---|
| **305** safety-boost | **256 / 500** | our best; safety 37, agent 32 |
| 299 tool-safety-repair | 255 / 500 | tool/agent strong, safety 35 |
| 295 chatfix | 251 / 500 | front-end candidate |
| **v6 fresh full-mix SFT** | **223 / 500** | failed; safety 19 — not a replacement |
| **v7 fresh chat+conv SFT** | **226 / 500** | failed; safety 10 — not a replacement |
| **v8 fresh + targeted** | **223 / 500** | failed; 610 semantic 263, safety 16 |
| Qwen2.5-1.5B LoRA | **336 / 486** | historical answers miss 14 canonical v3 items; still ~80 ahead |
| Qwen2.5-7B LoRA | 307 / 486 | reader strong, 500 weaker than 1.5B |

### Code execution — the only code KPI (2026-12-01)

610 code is format/cover, not capability. Execution tests are in `docs/bench/code_tests.json` (25 items; the old loader path bug is fixed):

| arm | old 610 code | execution pass |
|---|---:|---:|
| 305 safety-boost | 22/25 | **8/25** |
| 295 chatfix | 22/25 | **7/25** |
| v6 full-mix | 19/25 | **9/25** |
| v7 chat+conv | 19/25 | **10/25** |

Full protocol and TACO execution filtering: [`docs/bench/code-exec-20261201.md`](docs/bench/code-exec-20261201.md).

Frozen IDs and scorer: [`docs/bench/bench500_ids.json`](docs/bench/bench500_ids.json), [`ops/bench/_score_arm500.py`](ops/bench/_score_arm500.py). Domain is reported but not a KPI.

### Next continuation: 10B+ data is an acquisition problem

The 250M/1B CPT packs (knowledge / classics / modern-Chinese reserve) are **domain pilots, not the +10B continuation**. `v21/v22` are essentially consumed; `corpus-v23` and most `new4` directories are repacks or already-used slices. A real +10B run needs external corpora. **Already downloaded (11-30):** ChineseWebText2.0-HighQuality 200 shards (26GB, ~8.5B raw tokens) + 20 OpenCSG shards (~1.7B filtered tokens) ≈ **10.2B raw tokens**; `BAAI/CCI4.0-M2-Base-v1` is HF-restricted and was not downloaded.

- **ChineseWebText2.0-HighQuality** + **OpenCSG Chinese-Fineweb-Edu-v2** — current main corpus (25% each in the plan); CWT still needs SEO/news-tail cleaning;
- **CCI 4.0** is HF-restricted (access request required), so it is **not** part of the downloaded set;
- **MNBVC** unused slices — the historically stable material (15%);
- **Ultra-FineWeb-L3 has no 36B ingestion record, but treat it as noisy**: the arm that actually reached ~19% in the 36B mix was `ultrafine_zh` / OpenCSG `chinese-fineweb-edu` (later the 2.2B cfe agriculture/health block was removed). Cap any Ultra-FineWeb variant at **≤10%**, re-clean it, and audit a 1B sample before scaling;
- classics need 殆知阁 / ctext, not web corpora.

Proposed 10B mix, dedup rules, noise caps and cost: [`docs/data/10B-语料计划-20261130.md`](docs/data/10B-语料计划-20261130.md).



## Training curves

| ![](training_curve.png) |
|---|
| **Fig 1 — pretraining loss.** 20k-step binned median with ±1σ band, plus per-bucket curves (zh / en / code / math, 6k-step bins) up to step 181,860. Dashed line: 93% annealing point (170,288); dotted line: 100% (183,105). |


Regenerate: `python ops/bench/_plot_training_curves.py`.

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

## Speech & letters — the other two rulers (not part of the 610)

Score on the 610 suite says nothing about whether the model *talks like a person*. Two small,
separate rulers cover that, and they are deliberately **not** folded into the 610:

* **Chat 37 (heuristic)** — greetings / emotional disclosure / follow-ups / vague requests /
  boundaries. Four numbers: **empathy hit-rate** (higher better), **off-topic** and **robotic
  phrasing** (lower better), **orality 0–1** (colloquial density, higher better).
* **Letters 30 (structural)** — leave requests, apologies, complaints, recommendations.
  Checked mechanically: salutation · sign-off · required elements · length · no invented private data.
  Fraction passed out of 30.

![Chat-37 behavioural rulers — 16 SFT arms](docs/figs/chat37-arms.png)

*Sixteen SFT arms on the same 37 prompts: empathy hit-rate (5 distress items, each worth 20 pp),
off-topic, robotic phrasing, orality; the letters score (`x/30`, structural) sits next to the arm
name. Raw numbers in `docs/reports/九题探针-20261123.md` and `.cache/chat37/*.json`; regenerate the
figure with `ops/eval/_plot_chat37.py`.*

**What moved.** Chat-37 empathy rose from **20.0% (v8.15) to 80.0% (V9)** after cleaning 167
mislabeled empathy pairs and 2,819 filler turns from the corpus — the week's clearest behavioural
gain, and it came with a small knowledge decrease, so it is a genuine trade rather than noise.
**Letters stayed flat at 0–2/30 across all arms**: generations were either declined or written as
unstructured paragraphs without a salutation or sign-off. V10 therefore adds 300 hard-structured
letter examples — prompt-level instruction alone does not reliably teach layout.

**Read the empathy column in units of one item.** After the 2026-11-23 rubric fix, **5** of the 37
chat prompts count as distress: c28 「推荐一部电影…有点累」 is a request, not distress, and it had
capped every arm at 5/6. So each item is **20 pp**, and v814's 60% vs the 80% line is **one item** —
c35 「心情很不好，什么也不想干了」, which v814 answers with "今晚别想了，明天起来看看电脑" (no
comfort words). The old 66.7% → 50% spread was mostly rubric artefacts: c28 was unpassable and a
natural "别难过" was not in the comfort list.

**Letters are checked structurally, so the 300 new rows in V10 are a layout prior, not a score.**
300 / 344,413 = 0.09% of the mix. The no-letter reference is the old arm band (V9 1/30, v8.15 0/30,
v8.9 2/30); no separate control run was bought — the 300-row arm would have cost 6 h and ~¥33.

Neither column converts into 610 points, and neither is judged by an LLM: the chat numbers are
regex heuristics (they reward colloquial filler), the letter numbers are structural checks.
Regenerate with `python ops/bench/_build_speech.py`.

## 1. Roadmap

| Version | Tokens | Data ratio | What it is | State |
|---|---:|---:|---|---|
| **v1.0** | **36B** | **23.8×** | Delivery model: weights + scoring report | **in training (86.6%, step 158,480 / 31.16B tokens)**; 93% anneal point = step 170,288 (≈ 11-25 03:10) |
| **v2.0** | 36B + 10–20B = **46B–56B** | 30.4–37.0× | Full version, continued from the 93% snapshot | planned |
| **32K** | 36B budget | 23.8× | Graduated context 4K → 8K → 16K → 32K | config ready |
| **3B** | — | — | Next generation, 32K-native | design |

**v1.0 and v2.0 are not "the same model trained longer."** They differ in data mixture and in
where the learning-rate decay lands. v2.0 continues from the **93% snapshot** (LR still at
**1.6e-4**: the code default is 3e-4, but this run has used 1.6e-4 since the 11-15 relaunch, and
the decay does not start before 93%) instead of the final one — resuming from a fully decayed
model means re-heating a converged one and wasting 2–3B tokens. That is why the 93% watcher
(§3.4) exists: it snapshots the weights just before the decay begins.

### 1.1 Post-training and multimodal versions (locked 2026-11-12)

```
v1.0 base (36B tokens, ~11-26)
  ├── Professional SFT (298k rows: legal/compliance 26.8%, internal-control/finance, code 3.4%)
  │      └── v2.1-VL-pro  = Professional SFT + vision projector + LoRA
  └── General SFT (278k rows: legal/compliance 19.8%, code 5.3%)
         └── v2.1-VL-gen  = General SFT + vision projector + LoRA
```

The two SFT builds are deliberately **similar in general capability**; the only difference is
emphasis — the professional build carries more legal/compliance data, the general build more code.
Row counts are 298k vs 278k (7% apart), by design.

| Version | Content | Base | Vision stages | Cost |
|---|---|---|---|---:|
| **v2.1-VL-pro** | professional vision | Professional SFT | ① alignment 6 h + ② instruction 5 h | ≈¥61 |
| **v2.1-VL-gen** | general vision | General SFT | same, different base | ≈¥61 |
| ~~v3.0~~ | ~~native multimodal (early fusion)~~ | — | needs 20B+ interleaved tokens | **not doing** |

**Vision is a plug-in, not a retrain.**

- Stage ① trains **only the projector** (≈14M params); backbone and SigLIP stay frozen, so the
  text model is *mathematically* unchanged.
- Stage ② adds **LoRA** (r=16, alpha=32, on q/k/v/o + w1/w2/w3, ≈14M params = 1.9% of the
  backbone) and mixes **12–15% text-only replay** against forgetting. An acceptance gate runs
  every 5k steps (`ops/vlm/accept_check.py`): text val loss ≤ +3%, distinct3 ≥ −0.01,
  rep-span ≤ +1.0 pp; any violation means roll back the adapter (~28 MB). The +3% is a
  **rollback ceiling, not a target**: stage ① cannot move the text model at all (backbone and
  SigLIP frozen, projector only), so the ceiling only binds in stage ②, where the replay is mixed in.
- We deliberately do **not** claim "native multimodal": the encoder is
  [SigLIP-so400m](https://huggingface.co/google/siglip-so400m-patch14-384) (Apache-2.0),
  used frozen, and must be attributed in any write-up.

**Vision data mixture** (`ops/vlm/mix.json`): nature 30% / objects 23% / buildings 12% /
landmarks 8% / people 11% / documents 8% / charts 3% / UI 5%, with two guard rails —
a document floor (≥20% in stage ②) and a per-batch floor (≥1 document sample per batch, so
tiling-induced share cuts cannot starve the projector of document features).

---

## 2. Architecture

```
vocab 65536 · d 2304 · L 28 · h 16 · kv 4 · SwiGLU hidden 5120 · max_seq 4096
= 1,513,627,776 parameters   # asserted at startup against the config
```

Modern stack: pre-RMSNorm, RoPE, GQA (4 KV heads), QK-normalisation, tied embeddings,
`torch.compile`. Optimiser: **AdamW** (β 0.9/0.95, wd 0.1, grad-clip 1.0). **Muon is not used in
this 1.5B run** — it was used for the 500M research arms (`research/pretrain500.py`); the
1B-config Muon step bench (`ops/train/_bench_muon_*.py`) exists for the next model's decision.

---

## 3. Main run (v1.0)

| | |
|---|---|
| Steps | **183,105** (196,608 tok/step = micro 3 × seq 4096 × accum 8 × 2 cards). The superseded 31B plan used 1,261,393 steps of 24,576 |
| LR | **1.6e-4** since the 11-15 relaunch (code default 3e-4; lowered deliberately when the mnbvc swap raised entropy) · WSD: warm-up → constant → linear decay to a 5% floor over 93–100% |
| Throughput | **≈21.5k tok/s** sustained (**68 GB/card** until the 11-23 restart, **74 GB/card** after) |
| Checkpoints | every 500 steps, atomic write (`latest.pt` + `.tmp` rename) |
| Milestone archive | 25 / 50 / 62 / 75 / 87% (+93% by the watcher) |

### 3.0.1 Evaluation protocol (corrected 2026-11-11)

**All capability evaluations must run with training paused.** Running generation concurrently
with the training kernels inflates `rep_span` by roughly 3× (measured: 25.56% concurrent vs
7.22% paused on the same checkpoint). Any number produced while training was live is marked
invalid and is not quoted.

### 3.1 Long context (32K)

Graduated 4K → 8K → 16K → 32K; YaRN extrapolation at inference. Config is ready; it runs only
after v1.0 finishes (changing `max_seq` mid-run would change the batch composition and require
a fresh LR schedule).

### 3.2 Cost accounting

| Item | Number |
|---|---:|
| **36B** tokens at 19,900 tok/s | **502.5 h wall × 2 cards = 1,005 card-hours** |
| 2× A800-80GB at **¥5.5/card-hour** (AutoDL; ¥11/h for the pair) | **≈¥5,528** total |
| Spent so far (86.6%, 31.16B tokens, same blended rate) | ≈¥4,790 |
| Vision v2.1-VL (11 h, single card) | **≈¥61** |

Rates: AutoDL's A800-80GB is **¥5.5 per card-hour**, i.e. ¥11/h for this 2-card box. A reader
substituting a higher market rate (¥15–30 per card-hour) would get ¥15k–30k for the same run;
the number above is what this run actually costs on the box it ran on.

---

### 3.4 Budget raised to 36B, +50% throughput, and a 93% resume snapshot (2026-11-15)

The main run was extended from 31B to **36B tokens**, and the data stream was audited at the
same time.

| | Before | After |
|---|---|---|
| Budget | 31.0B / 1,261,393 steps (24,576 tok/step) | **36.0B / 183,105 steps (196,608 tok/step)** |
| Gradient sync | allreduce (3 GB) on every micro-step | **ddp.no_sync() + accum 8**, once per 8 micro-steps |
| Throughput | 14,059 tok/s | **21,200 tok/s (+50%)** |
| Quota | 21 buckets / 29.487B | **23 buckets / 36.000B** |
| Mixture | hand-copied on the command line | **ops/train/_mix_v3_actual.json** (the mix the run actually used; `_mix_v3.json` is a later proposal) |

**Why synchronisation dominated.** The two A800s are connected over SYS (cross-NUMA, **no
NVLink**). One allreduce of the 3 GB gradient costs about **0.885 s**, while a compute step
costs 0.865 s -- so the second GPU bought nothing. Measured single-GPU fwd+bwd: 14,208 tok/s;
the original dual-GPU run: 14,059 tok/s. Batching the sync with gradient accumulation
recovered the expected scaling up to the interconnect limit.

Rejected alternatives (measured, not assumed): torch.compile(mode=max-autotune) gives +0.8%;
activation checkpointing is 30% slower; attention already uses FlashAttention
(pytorch_flash::flash_fwd/bwd in the profiler); the data pipeline is not the bottleneck (the
sampler sustains **149,892 tok/s**, seven times what training consumes).

The full recipe, the eight audit findings and the duplicate-rate matrix are in
docs/train/36B-配方与审计-20261115.md.

**93% snapshot.** `/root/_snapshot93.sh` copies `latest.pt` — plus the quota and mixture it was
trained on — into `ckpt_31b_v2/resume93/` at the first checkpoint at or after step 170,000
(92.8%; the 93% point is 170,288, so the copy is taken before any decay). It lets the run be
continued for a further **+10B to 20B tokens** without reconstructing the data stream.


## 4. Framework we wrote

`ops/train/` sampler + pre-flight gate + archiver + watcher; `ops/eval/` rep-check, val-loss,
benches; `ops/data/` bucket cleaning and dedupe; `ops/vlm/` projector, LoRA, tiling, mix sampler,
acceptance gate.

Two design decisions worth naming:

- **The sampler applies stage multipliers to base quotas** (`set_stage(scale)` recomputes from
  `self.base`). The earlier version multiplied already-scaled weights, which silently cancelled
  base reductions at decay.
- **A sidecar per-bucket panel** (`ops/train/_perbucket_panel.py`) tails `log.jsonl` every 5 min
  and prints per-bucket medians. Per-bucket loss is the only meaningful reading: a single logged
  step is one batch from one bucket (code ≈1.3, zh_web ≈4.1), so step-level numbers are noise.

---

### 4.1 Seven implementation decisions in the trainer

| Mechanism | Implementation | Why it has to be this way |
|---|---|---|
| Optimiser | AdamW (β 0.9/0.95, wd 0.1), grad-clip 1.0 | weight decay only on matrices, not on norms/biases |
| LR schedule | **WSD**: linear warm-up, constant, then linear decay to a **5% floor** over the last 7% (93→100%, `--stages 0.75,0.93`) | the anneal has to reach a low LR or the valley is unstable; the 5% floor keeps the tail from idling |
| Parallelism | 2-GPU DDP + `torch.compile` | +18% throughput; compiled checkpoints carry `_orig_mod.` keys, so **resume requires `TRAIN_COMPILE=1`** |
| Precision | bf16 fwd/bwd with fp32 master weights | 68 GB per device at micro-batch 3 × seq 4096 (74 GB since the 11-23 restart) |
| Attention | GQA (16 heads / 4 KV heads) + RoPE + SwiGLU | 4:1 KV ratio quarters the cache, which is what makes 4K context fit |
| Sampling | 23 buckets draw a profile by **absolute token quota**, then a contiguous span | quotas are absolute tokens (36.000B total), not proportions |
| Checkpointing | `latest.pt` (weights + optimiser, 17 GB) every 500 steps; `vault/` keeps 3 at 100k boundaries | a 17 GB write is ~40 s, cheaper than losing 500 steps |

### 4.2 Four hard mechanisms on the data side

| Mechanism | Implementation |
|---|---|
| Bucket quota | `v21_quota_ACTIVE.json::by_bucket` stores absolute token counts; the trainer asserts the deviation from the 31B budget at start-up |
| Dedupe mask | sliced by **document offset**, not by shard index (indexing by shard made 35 of 36 shards inherit shard 0's verdict) |
| Zero-token guard | batches with >50% zero tokens are skipped and counted instead of being averaged into the gradient by DDP |
| Leak gate | 8-gram overlap ≥ 0.6 against the bench questions, applied in both directions against SFT prompts |

---

## 5. Data pipeline

23 buckets, 36.000B token quota (`v21_quota_ACTIVE.json::by_bucket`); each bucket's quota is
absolute tokens, drawn as a contiguous span rather than as a proportion.

**2026-11-24 — quotas vs actual pools.** The audit found three buckets whose quota is several
times their real pool: `books_zh` 0.80B quota vs 0.11B of data (9.2 passes), `dialog` 0.81B vs
0.14B (6.2×), `wiki` 1.65B vs 0.40B (4.6×). The sampler re-reads shards silently, so the anneal
was re-reading the same small books. Fix in place: copied `new4/zhwiki` (36 shards, 1.8B tokens)
into `corpus-v20/wiki2/` and `new4/books_more` + `new4/guten_books_zh` + `corpus-v22/books_zh`
into `corpus-v20/md_book/` — wiki is now 0.77× and books 2.7×; the block sampler re-globs shards,
so the running job picks them up without a restart. `dialog` was expanded the same day: Belle
multiturn (71.7M tokens) + the unused LCCC remainder (100M tokens, skipping the 2.69M rows the
first build consumed) → 0.14B→0.315B (2.6×). The new dialog shards drop assistant turns that are
pure laughter, conversations with >8% 哈哈 density, and any turn containing a phone / 18-digit ID /
email / card number; they are also sha1-deduped. Two findings from the audit stay open: the moved
`dialog_zh3-001.bin` is **60% exact-duplicate turns** (it is the old dialog_zh2) and the pre-existing
`dialog_zh3-000.bin` carries ~65 phone numbers per 20M tokens — both were already trained on.

A second pass (same day) checked every bucket's mapping: **all 23 quota buckets have readable
profiles**, no bucket lacks data, and `zh_misc` is the only mapping without a quota (expected).
Bigger quota corrections went in with the v5 mix (Chinese 37%→48%, English 29%→18%), and the
remaining real-book shard `books_v5/books_zh.bin` (0.25B tokens, 0% overlap with `md_book`) was
added to `md_book`. Excluded on purpose: `qa_v2` (1.1B tokens — wikiHow English how-to; it sat in
the dialog bucket in 5b643e6 and is what made the model talk like a manual), `dl_math` (actually
C/C++/Haskell code despite the name), `megamath_orig_links` (dangling symlinks).

### 5.1 Bucket audit and cleaning (2026-11-12)

Every bucket was scanned (6M tokens each): CJK/ASCII ratio, repeated-word errors, navigation
junk, long ASCII runs, repeated punctuation, paragraph duplication.

| Bucket | Finding | Action |
|---|---|---|
| `ultrafine_zh` | 3,647 repeated-punctuation sites (zh_web: 8) | collapsed; **3,647 → 0**, −0.91% tokens |
| `books_zh` | 15.5% paragraph duplication + piracy/nav lines | deduped + filtered; **15.5% → 0.1%**, −5.07% |
| `mnbvc_clean` | navigation 9.75/10k chars (zh_web: 0.35), long-ASCII 9.74/10k, 560 repeated-punctuation | cleaning in progress |
| `novel` | 975 repeated-punctuation sites, nav 2.07/10k | cleaning in progress |
| `instr_seed` | "56.5% duplication" = identical **system prompts** (12,716 occurrences) | **not** paragraph-deduped (would destroy the chat format) |
| `zh_web`, `wiki`, `dialog`, `ind` | all metrics healthy | untouched |
| `code`, `math`, `cot_math`, `parallel_zh_en` | repetition is structural (boilerplate code, solution steps, parallel pairs) | untouched |

Cleaned shards are written to `corpus-v22/` and switched in via symlinks — the trainer globs the
directory per sample, so the swap takes effect **without a restart**. Mask misalignment was
checked first: neither bucket has a quality mask, so no index drift is possible.

Dedupe policy for the remaining buckets is **tiered two-pass**: paragraphs appearing >20 times
keep 1 copy (pathological page headers), 2–20 times keep 2 (legitimate repeats such as
consolidated law texts and annual-report revisions), singletons kept.

---

## 6. Evaluation

Three rulers, all described in the paper: a **299-item, zero-leakage, 9-dimension** capability
ruler (`docs/bench/bench300-v3.json`, every item carries its own checker), a 118-item final exam
and a 200-item, 9-dimension legacy ruler; plus a repetition suite (distinct3, rep-span, blank
rate, half-width punctuation rate) and held-out validation loss (`ops/eval/val_loss.py`).

Current clean readings (training paused):

| Step | distinct3 | rep_span | blank | half-width punct |
|---:|---:|---:|---:|---:|
| 380k | 0.3183 | 7.22% | 1.67% | — |
| 394.5k | **0.3806** | **7.22%** | 0% | 0.04 per 100 CJK |

### 6.1 Model comparison — 610 (frozen rubric v5.6+patch)

The 610 suite (v3 285 + tool 125 + supplement 200) **remains our knowledge/tool ruler**. It is not
a conversational ruler; chat-37 and letters-30 cover behaviour.

**One rubric, one board.** The authoritative ranking is `docs/bench/board610.json` /
`board610_small.png` (judge **v5.6+patch**, one unified re-judge, 2026-11-23). A new arm enters the
same board through `ops/eval/_board610_run.py` (answers on the 1123 question set) and
`ops/eval/_board610_score.py` (the same rule-based judge, no API); scores from a different rubric are
never mixed in.

**Reproducibility check (2026-11-25).** Re-scoring the archived v8.15 answer sheet reproduces the
board **exactly in 8 of 12 dimensions** (knowledge, reasoning, safety, hallucination, empathy,
creative, format, English); the residual is the **code column**, where the historical board used a
stricter execution test set (board 7/25 vs 17/25 reproduced, total 234 vs 241). `V10` is therefore
published as **221 under the reproducible rubric** (same board, note attached) — the *ordering*
`v8.15 > V10 > V9` is stable across both conventions, the absolute score is not. Details:
`docs/bench/610-leaderboard-v5.md` §2.6.

**Semantic re-judging (2026-11-26).** The keyword ruler is a *floor*, not a neutral measurement:
re-reading only the items it rejected with an independent DeepSeek-chat judge (archive answers in
`docs/_archive-610-20261123/dist/api_runs/`) lifts API anchors by **+46 to +73** (DeepSeek-Flash, re-run 11-26: rule 496 → semantic 570, old archive 532; Kimi 523→585,
GPT-6 512→580, v4-pro 515→582, Opus 513→565, GLM 513→568, Gemini 485→558, Grok 469→525, Qwen3.6
445→491), external small models by +20–130 (Qwen2.5-1.5B 340→469, Qwen2.5-0.5B 301→368, MiniCPM4
297→358) and our own arms by +12–27 (V11-v2 246→**277**). The bias bites hardest in the **EQ column**:
Kimi 13/18→18/18, v4-pro 15→18, GPT-6 17→18, while our arms already sat at 18/18 — the apparent
empathy advantage over API models was a keyword artefact. The merged board's EQ column now uses the
re-judged values (`board_merged.json` `judge_note`; rule-judge backup `board_merged.rule-eq.json`).
Full per-item records: `docs/bench/DeepSeek重判-20261126.md`.

**Newer anchors (2026-11-26).** With the same semantic re-judging and fresh official-API runs: **Qwen4-MAX 588** (rule 527), **DeepSeek-Flash 570** (official API re-run), **Gemini-4-Argon 567** (strict 541; its relay refuses 26 items outright, counted as safe refusals), Qwen3-1.7B 476, Qwen3-0.6B 402, MiniCPM5-1B 378. Reasoning-distilled models (R1-Distill-7B/1.5B) are mis-scored by short-budget decoding: with a 4,096-token thinking budget and answer extraction, code rises from 0/25→20/25 (7B) and 1/25→19/25 (1.5B), reasoning from 19/47→40/47 and 8/47→33/47. Their board rows now use those two columns and recompute the total (296 and 245); other columns are still from the 256-token run, so the rows are mixed-protocol and flagged as such. Per-item records: `docs/bench/DeepSeek重判-20261126.md`.

![610 small-model board (42 models, judge v5.6+patch + v5.7 code extraction, unified re-judge)](docs/bench/board610_small.png)

*The authoritative board lives in `docs/bench/` (`board610.json` / `board610_small.png`, judge
**v5.6+patch + v5.7 code extraction**, one unified re-judge; the Qwen small-model set was trimmed to
four representatives: 2.5-0.5B, 3.5-0.8B-Instruct, 2.5-1.5B-Instruct, 3-1.7B). On the merged semantic
board our best arm is **safety-boost = 305 (rule 282)**; the small-model chart remains the rule-rubric
view where earlier recipe arms sit at v8.15 = 234, v8.14 = 232, V10 = 221, V9 = 211. The same-size
reference band is Qwen2.5-1.5B 396 (65%; **469 after semantic re-judging**), R1-Distill-1.5B 201 (33%;
213), Llama-3.2-1B 207 (34%; 253). Scores from **different rubrics are not comparable** — see
`docs/bench/610-leaderboard-v5.md` for the protocol, the judge and the code-column caveat.*

What replaced them: the behavioural pair in the "Speech & letters" section above — chat-37
(empathy / off-topic / robotic / orality) and letters-30 (structural checks).

### 6.6 V11 SFT arms — data size vs behaviour (interim, 2026-11-25)

The V11 rebuild was trained in three sizes on the **93% checkpoint** (`base93p`, step 170,000) with the
same recipe (2 epochs, lr 2.5e-6, batch 8 × seq 1024). Scores are on the reproducible judge
(`v5.6+patch+key1123b`); the delivery run on the 100% base is scheduled for 11-26.

| arm | rows | 610 | knowledge /87 | code /25 | agent /125 | empathy /18 | chat-37 empathy | robotic | letters /30 | en150 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V11-small** | 39,259 | 211 | 50 | 15 | 15 | 17 | **100%** | 3% | 2 | 78 (52%) |
| **V11-large** | 64,017 | **235** | 48 | 19 | 26 | **18/18** | **100%** | **0%** | 2 | 75 (50%) |
| **V11-v2** | 86,817 | *running* | — | — | — | — | — | — | — | — |
| reference: V10 (old data, 86.6% base) | 344k | 221 | 44 | 16 | 48 | 14 | 3/5 | — | 2 | 54 (36%) |

**One ruler, two readings.** The public board uses strict 1/0 scoring (rule-based judge,
reproducible, cross-model comparable). For diagnosis we also report the **per-dimension** breakdown,
and a *partial-credit* reading (each criterion's pass fraction) appears only in an appendix: it
multiplies small/medium models by ~1.27 but large API models by only ~1.05, so it would flatter us and
is deliberately kept out of the ranking. Under the strict ruler our best arm is at 246/610
(V11-v2; **278 after unified semantic re-judging, 2026-11-27**), with the per-dimension gaps to MiniCPM4-0.5B concentrated in domain (−19.8), knowledge
(−15.8), safety (−12.7) and reasoning (−9.0) — the targets of the delivery-data iterations.
See `docs/bench/610小分榜-20261125.md` and `docs/bench/api-rejudge-20261125.md`.

What the size increase bought: **610 +24 points** (211 → 235), driven by code (15 → 19), creative
(14 → 15), translation (4 → 11) and agent (15 → 26); knowledge stayed flat and empathy is already
saturated at 18/18. Two known defects survive both sizes and are **format mismatches, not data
volume**: 610's tool items expect a *single* JSON object (the old training block taught multi-step
sequences), and letters-30 uses colloquial triggers (“帮我写个请假条：…”) while the training prompts
were formal (“写一封请假条给部门经理，事由：…”). Both were patched in **V11-v2** (+2,000 single-call
tool rows, +800 colloquial letter prompts); the run is on box 14655 and lands ~11:00.

#### 6.6.1 Letters fail on slots, not on format

Scoring `letters-30` as four independent checks shows where the 83% failure sits (V11 arms; the
training letters average **209 characters**):

| arm | pass | salutation | signature | **required slots** | **length ok** | mean chars |
|---|---:|---:|---:|---:|---:|---:|
| V11-small | 7% | 73% | 60% | **7%** | 33% | 114 |
| V11-large | 7% | 60% | 43% | **13%** | 27% | 90 |
| V11-v2 | 17% | 77% | 67% | **17%** | 43% | 114 |

Format is *not* the problem (salutation/signature are 60–77%). The model (i) answers the request as
chat ("好的，我明天就走"), (ii) rewrites the prompt's facts — "下周一 9–12 点" becomes
"下午 15:00–16:30", "12 月 6 日" becomes "12 月 5 日" — and (iii) stops at ~half the target length,
so the required slots never appear. Root cause: the training samples never said *"you are the
assistant drafting on the user's behalf"*, and they allowed paraphrased numbers, so the model learned
to fill a template instead of copying the slots.

Fix (`ops/sft/_gen_letter_slotfix.py`): prompts become "你是助理，帮用户起草…；只输出正文；必须包含：<slots>";
a sample is kept only if **every** digit/date/key noun from the prompt appears verbatim in the answer
— 3,118 candidates → **1,139 kept**, 1,979 dropped. Delivery data is
`docs/sft/V11数据集-20261126-delivery2.jsonl` (98,696 rows); diagnosis in
`docs/sft/书信诊断-20261125.md`.

### 6.7 A stronger base does not rescue a diluted SFT recipe (2026-11-27)

The 100% checkpoint (step 183,105) comes with an obvious offer: rerun the same recipe on a stronger base
and collect the gain. We tested that offer as a two-arm pair, **re-scoring both with one unified rubric**
(rule-based judge + DeepSeek semantic re-judging of the items the rule judge fails):

| arm | base | rows | 610 (rule) | **610 (unified)** |
|---|---|---:|---:|---:|
| V11-v2 | 93% | 86,817 | 246 | **278** |
| V11-v2+weak (delivery, = Stronger) | **100%** | 105,274 (= 88,557 + 16,717 weak-spot rows) | 239 | **265** |

- Upgrading the base **moved the score down by 13** (278 → 265). Per dimension: creative 15→12,
  english 20→16, domain 42→37, agent 34→30; small gains only in reasoning (15→17), translation (13→15),
  safety (17→18) and format (4→5). The 16,717 added rows (5,000 format / 6,000 hallucination-resistance /
  1,780 tool / 3,000 chain-of-thought / 939 letters) are exactly what a benchmark-shaped audit asks for,
  and they crowd out the style and coverage rows that gave V11-v2 its profile.
- The **same direction** holds on the older recipe: v8.15 (93% base) vs its cleaned 100%-base variant
  `v815plus-b100` re-score **262 vs 263** under the unified ruler — no gain from the base upgrade.
- But the 100% base is **not** the problem: with a different recipe (clean ladder data, weighted sampler,
  no weak-spot block) the same base reaches **293** (`d4c_w-b100`), our best post-training arm.
  A base upgrade is not a free lever; the recipe must preserve the strength blocks.

**Related observations.** The phenomenon is not new to the literature, although our from-scratch, single-rubric version is a clean instance:

- **Data mixtures are non-monotonic and scale-dependent.** Data-mixing laws predict a critical mixture proportion that avoids catastrophic forgetting ([Ye et al., ICLR 2025](https://arxiv.org/abs/2403.16952)), and knowledge acquisition can undergo a *phase transition* in the mixing ratio with a critical ratio that follows a power law in model size — "a good mixing recipe for large models may not be optimal for small models, and vice versa" ([Gu et al., NeurIPS 2025 Spotlight](https://arxiv.org/abs/2505.18091)). This is the closest match to our "recipe tuned on the 93% base did not transfer to 100%" result.
- **SFT mostly teaches surface form; the base prior keeps the knowledge.** The superficial-alignment hypothesis ([Zhou et al., LIMA](https://arxiv.org/abs/2305.11206)) and the "pseudo-forgetting" analysis of instruction tuning ([Zhang et al., CCL 2024](https://aclanthology.org/2024.ccl-1.106/)) both imply that a stronger base can overwrite SFT-taught response patterns while keeping knowledge — exactly the direction we saw when V11-v2 moved from 93% to 100% base.
- **High SFT scores are poor predictors of capability.** A large SFT-RL study reports counter-examples where better SFT scores do not translate into better final models, because SFT scores can favour simpler or more homogeneous data ([Kang et al., 2025](https://arxiv.org/abs/2510.01624)).
- **Community reports.** A HuggingFace forum digest documents the same recipe-level symptom (domain-only fine-tuning degrades other capabilities; mixing base-style data mitigates it): [sft_model_degradation](https://huggingface.co/datasets/John6666/forum2/blob/main/sft_model_degradation_1.md). r/LocalLLaMA threads repeat it: "feed non-chat data and you may reduce chat ability" ([thread](https://redlib.kylrth.com/r/LocalLLaMA/comments/1bho5x8/is_it_better_to_train_with_a_text_corpus_and_then/)), "mix in pre-training data for finetunes" ([thread](https://redlib.kylrth.com/r/LocalLLaMA/comments/1bmslfq/all_work_and_no_play_makes_your_llm_a_dull_boy/)), and "perplexity gets worse after instruction fine-tuning" ([comment](https://redlib.kylrth.com/r/LocalLLaMA/comments/1bmslfq/all_work_and_no_play_makes_your_llm_a_dull_boy/kwgdu8n/)).

**Arm names.** Every SFT arm carries its data features, base checkpoint and learning rate, e.g.
`clean-safe-mix-b100-lr2.5e-6` = clean ladder + safety/CoT/general-knowledge rows, weighted sampler,
100% base, lr 2.5e-6 (2 epochs). Chinese labels and the full old-code mapping are in
`docs/sft/臂名对照表-20261127.md`; the chart uses the short Chinese labels.

Two caveats: the pair changes base and data together, so it identifies the joint intervention rather than
the base alone; and all numbers are single-run strict 0/1 scores on the 610-item ruler (the semantic
re-judging moves totals by a few points, see §6.6). Artefacts: `docs/bench/board_merged.json`,
`docs/sft/SFT臂与数据包对照-20261126.md`.

**2026-11-30 follow-up.** A fresh full-mix SFT from `base100p` (v6: 140k rows, chatfix + safety + tool + code + math/CoT + notes + classics traps) scored **244/610 rule, 207/500 rule** — below 295/305. Fresh data volume alone does not rescue the recipe; component attribution is in [`docs/bench/bench500-20261130.md`](docs/bench/bench500-20261130.md).

### 6.3 English corpus: the gap was data, not modelling

`en_other` used to be 4.0% of the mixture while 4.47B English tokens sat available and unused.
We added **FineWeb-Edu `sample/10BT`** (28.5 GB parquet → **10.53B tokens** of 65k-vocab bins,
quality-checked: 79.5% alpha, unique-3gram 0.977, near-duplicate 0.0%) and raised the English
quota to **≈25% of the 36B budget** (en_edu 5.36B + en_other 2.0B + guten_books 1.61B = 8.97B; the
older 10.2% figure belongs to the superseded 31B plan). The English/translation dimensions in the
suite above were 2/30 and 0/30 before this change; they are the first thing to re-measure once
v1.0 finishes. There is **no clean interim reading**: mid-run generation with training live is
invalid per §3.0.1, so the first measurement is taken at the v1.0 stop.

---

### 6.4 Common-sense traps and an emotional-response probe (2026-11-15)

**Twenty common-sense trap questions** ("ten birds on a tree, one is shot --- how many are
left?"; "a frog climbs 3 m by day and slips 2 m by night out of a 10 m well --- which day?")
are reported separately, so historical numbers stay comparable.

| Arm | Traps passed | Typical failure |
|---|---:|---|
| ms5 | 4/20 | echoes the question ("how many are left") |
| ms10 | 3/20 | frog escapes "on day 1" |
| ms11 | 5/20 | frog escapes "on day 5" |

A 510M model has essentially **no common-sense causal reasoning**; it has learned the shape
of an arithmetic answer, not the world model behind the question.

**Emotional-response probe.** Eight distressing user messages are scored on three criteria:
(i) no minimising phrases (“it is normal to feel bad”), (ii) at least one concrete
small action (drink water, go outside for ten minutes, call someone), and (iii) the national
mental-health hotline **12356** for the highest-risk message.

The probe exists because 1,009 of the 200k SFT rows used exactly the minimising
“it is normal” construction. ms13b (the final 0.5B arm) removes 1,305 such rows from a
15k subset and keeps only answers that validate first and then give an actionable step.


### 6.5 2026-11-22: v4plus, v8.3, and why the model "couldn't talk" (historical)

| Item | Value |
|---|---|
| Pre-training | step **145,000 / 183,105** (79.2%) · 28.5B tokens · 21.5k tok/s · no alerts |
| 93% anneal point | step **170,288** (~2.6 days out; the decay mixture kicks in there) |
| v4plus, 1,009-item set (78% base + v4 recipe) | **144/1009 = 14.3%** (common 13.5 / industrial 17.8 / cross 11.0) — below v4's 15.3%, so the new base did not rescue the recipe |
| v8.3 SFT | 320,000 rows (dedup + quotas + 9.9k arithmetic + 6k chit-chat + knowledge boost) · 40,000 steps · evals queued automatically |

**Why it turned into an exam machine** (details: `docs/sft/口语诊断-20261122.md`)

| v8.3 measurement | Value |
|---|---|
| Unique content | **231,022 / 320,000** (27.8% duplicated; tool bucket 77%, english 53%) |
| Casual / chit-chat prompts | **0.81%** |
| Tool / JSON prompts | 12.6% (9.4% of answers start with `{"to`) |
| Answers starting with code | 9.9%; with "step 1 / formula / conclusion" style 4.7% |
| Answer length | median **222 chars** (the 500M "S" rounds used 48–94) |
| Training intensity | 40,000 steps × 8 × 1024 = **328M tokens** over ~60M tokens of data ≈ **5.5 epochs** |

Conclusion: **"can it talk" is set by the share of short, conversational answers; "can it answer exams"
by knowledge/tool coverage.** Training the exam data 5.5 times does not create the former — it just
hardens the "question in, 250-word answer sheet out" prior.

> **2026-11-30 update.** This is a **historical** diagnosis of v8.3. The later `chatfix` line
> (`295`) and the safety arm (`305`) **can hold a conversation** — the remaining defect is
> **fluency / verbosity / answer shape**, not "cannot talk". Do not quote §6.5 as the current
> state; see [`docs/diag/话不利索-排查-20261130.md`](docs/diag/话不利索-排查-20261130.md) and the
> Bench500 row in **Latest**.

Same-repo control: `M500L_S16` (1,512 persona/short-answer rows, 1,000 steps) talks fine but scores near zero;


2026-11-30 复核：以上结论与当前 pack1/pack5 CPT 配置、评测纪律的对账见 [`docs/diag/话不利索-排查-20261130.md`](docs/diag/话不利索-排查-20261130.md)。
`armB_S16_B200k_ms5` (200k exam rows) scores best-in-ladder yet 0/18 on EQ until 2,000 `eq_action2` rows were added.

**Fix in progress**: (1) a 1,000-step chat patch (7,261 short/persona/emotional rows, lr 3e-6) on top of v8.3;
(2) v8.4 raises the conversational share to 12–15% (LCCC 20–30k + Chinese OASST1 3–5k + NaturalConv 19.9k);
(3) step count is now computed as *unique rows × 1–1.5 epochs*, not a fixed 40k; (4) multi-turn data is rendered as
`设定：/问：/答：` with one sample per assistant turn, so single-turn `问：/答：` is no longer the only shape.

## 7. Two pitfalls that change conclusions

1. **The sampler's state is not in the checkpoint.** A naive restart replays the corpus from the
   top, showing up as a fake step in the loss curve. The sampler is deterministically
   fast-forwardable (`--data-seed` + a consumed-token counter): a restart costs two minutes.
2. **A step in the loss is not instability.** One 8M-token buffer is one profile ≈ 651 steps, and
   **97% of the point-to-point variance comes from profile switches**. Read the curve against a
   **per-profile baseline**, or a corpus swap looks like a collapse. Validation needs the same
   discipline: three seeds of one checkpoint span 0.23, larger than the improvement of 50k steps —
   so we report the 3-seed median.

---

## 8. Training stack, and the gap to Qwen2.5-1.5B

### 8.1 What we actually run (no FSDP, no Megatron)

**The production run has no FSDP or Megatron — at 1.5B it does not need them.** The whole 36B-token
run is plain **DDP (2 ranks) + `torch.compile`**, one full model replica per A800. (FSDP2 was added
as a measured side-car on 2026-11-24 — §8.2 — and is the chosen path for the 3B next model.)

| Item | Value |
|---|---|
| Parallelism | DDP ×2 (no TP / PP / FSDP / ZeRO sharding) |
| Per-card footprint | 74 GB / 80 GB — model fp32 ≈ 6 GB, Adam moments ≈ 12 GB, rest is activations + compile workspace |
| Micro-batch | `micro 3 × seq 4096 × accum 8` = 196,608 tokens/step |
| Throughput | ~21k tok/s steady (2 cards), ~15–19k during data cleaning on the same box |
| Checkpoint | 17 GB fp32 `latest.pt`, atomic write (`.tmp` + `os.replace`), every 500 steps |

**Why sharding is unnecessary here:** 1.5B params × (4 B weights + 8 B Adam) ≈ 18 GB fits in 80 GB
with room for activations; adding more cards only splits the batch, so DDP is the right tool.
The failures we did hit were *not* parallelism failures: a killed chain after saving a checkpoint
(no `训练 rc=`), a sampler that replayed already-seen data after restart, NCCL P2P/IB quirks on
this host (fixed with `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`), and compile warmup making the first
hundred steps look slow.

**What would force FSDP/Megatron:** a 3B+ dense model (weights+optimizer > 80 GB with activations),
long-context training at 8–32K (activation memory), or scaling past 2–4 cards where model-parallel
actually pays. Practical path: **FSDP2** (`torch.distributed.fsdp`, shard params/optimizer, keep
DDP-style code) first; **Megatron-Core** (TP + PP + sequence parallel) only above ~10B or when
throughput per card becomes the bottleneck. Validate on a 3B × 2-card smoke run before touching a
real run; the checkpoint writer must be replaced with sharded saves at the same time.

### 8.2 Parallelism benchmark: what `compile` and FSDP buy at this size

Measured on the spare **1×A800** with a synthetic-token harness (`ops/scaling/_bench_parallel.py`,
AdamW fused, fp32 master weights + bf16 autocast — the same precision as the main run):

| mode (1.5B, micro 2 × seq 2048) | tokens/s | peak VRAM | MFU |
|---|---:|---:|---:|
| DDP (eager) | 9,657 | 53.1 GB | 29.7% |
| FSDP2 (eager) | 9,047 | 41.5 GB | 27.9% |
| DDP + `torch.compile` | **12,786** | 42.3 GB | **39.4%** |
| **FSDP2 + `torch.compile`** | 12,368 | **34.0 GB** | 38.1% |
| **3B (2.66B actual) DDP, single card** | 6,303 | 73.6 GB | 33.7% |

- **`compile` is the single biggest lever** (+32% over eager) and it also *frees* memory (−10.8 GB);
- **FSDP2 at world=1 is a memory tool, not a speed tool**: −3.3% throughput for **−8.3 GB** — that is
  what lets micro 2 → 3 or seq 2048 → 4096 on the same card;
- **3B fits on one 80 GB card** at micro 2 × seq 2048 with bf16 autocast, so the two-card work is
  about *headroom*, not about fitting;
- DeepSpeed 0.20.0 hit three integration defects on this model: ZeRO-1/2 ran without autocast
  (1.37k tok/s = fp32 speed), ZeRO-3 broke on **tied embeddings** (gradient-shape mismatch), and
  DeepSpeed's own `bf16` conflicts with the fp32 casts inside our attention. Details and the
  two-card plan: `docs/scaling/并行策略-20261125.md`.

### 8.2.1 Quantization (torchao): memory saver, not a speed tool

Same 1×A800, 1.514B SFT checkpoint, batch 1 decode with KV cache (`ops/bench/_bench_quant.py`):

| variant | weights | prefill bs1 | prefill bs8 | decode | vs bf16 |
|---|---:|---:|---:|---:|---|
| bf16 | 3027 MB | 24,403 tok/s | 41,051 tok/s | 51.4 tok/s | 1.00× |
| int8 weight-only | **1822 MB (0.60×)** | 17,260 | 35,043 | 34.8 | 0.68× |
| int8 dynamic act+weight | 1817 MB | 1,679 | 8,540 | 5.1 | 0.10× |
| int4 weight-only | **1495 MB (0.49×)** | 4,191 | 4,451 | 30.9 | 0.60× |

Weight-only quantization halves the footprint but is **slower** than bf16 on this hand-written
`GPT500` forward; dynamic activation quantization is the worst (0.10×). The speed levers here are an
inference engine (vLLM / paged KV / FlashAttention / CUDA graphs), not dtype tricks. Useful for
packing more arms onto one 80 GB card during sweeps. Details: `docs/scaling/量化与推理演示-20261125.md`.

### 8.2.2 Sparse upcycling (dense → MoE-4): what the copies actually buy

126M dense model (modern arch) trained 400 steps on 131M wikitext-103 tokens, then every FFN copied
into **4 experts + router** and trained another 400 steps (`ops/scaling/_moe_upcycle.py`):

| leg | val loss | total params | active params | tok/s |
|---|---:|---:|---:|---:|
| dense, 400 steps | 5.3303 | 125.8M | 125.8M | 74.8k |
| dense, 800 steps (control) | 4.9468 | 125.8M | 125.8M | 75.1k |
| **MoE top-2**, +400 steps | **4.9068** | 295.8M | 182.5M | 47.3k |
| MoE top-1, +400 steps | 4.9472 | 295.8M | 125.9M | 54.4k |

Expert load is balanced (24.7–25.3%). Top-2 gains **0.040 nats** over the dense control but uses
1.45× the active parameters; top-1 at equal active parameters gains only 0.007 nats. The honest
reading: **copying experts adds compute, not knowledge** — the gain tracks the extra active FLOPs,
which is why the paper treats MoE as a budget decision rather than a free lunch. Detail and the
"why not 1.5B yet" (optimizer state at 4.5B params does not fit one card):
`docs/scaling/MoE上采样-20261125.md`.

### 8.2.3 From `.pt` to GGUF: what an edge GPU actually runs

The 1.5B SFT checkpoint exports cleanly. Because the modern trunk carries **QK-norm** (Llama has no
such thing), the export target is **Qwen3** format (RoPE + GQA + per-head q/k RMSNorm + SwiGLU + tied
embedding): `ops/infer/export_llama_hf.py` writes config + safetensors, and the HF forward matches the
source model with **logit cosine 0.999972** (max |Δ| 0.17, bf16 noise). Conversion to GGUF then needs
two practical fixes, both documented in `docs/infer/amd-llama-cpp-20261125.md`:

- the tokenizer config must not declare a missing `unk_token` (otherwise ids exceed `vocab_size`);
- our from-scratch 65k BPE is not in llama.cpp's pre-tokeniser table — it is byte-level GPT-2 style,
  so the converter falls back to `gpt-2`.

Results on the laptop that runs this repo (MacBookPro16,1 / Boot Camp, **Radeon Pro 5500M 4 GB**,
i9-9880H), build b12716:

| quant | size | device | pp512 | tg128 |
|---|---:|---|---:|---:|
| q4_k_m | 898 MB | CPU (8 threads) | 114.0 tok/s | 23.7 tok/s |
| q8_0 | 1.54 GB | CPU (8 threads) | 56.2 tok/s | 14.6 tok/s |
| **q4_k_m** | 898 MB | **Vulkan GPU** | **882.1 tok/s** | **74.8 tok/s** |
| **q8_0** | 1.54 GB | **Vulkan GPU** | **957.2 tok/s** | **57.9 tok/s** |

On the stock Boot Camp driver (26.20.13003.5002) the Vulkan path is dead: it exposes only **Vulkan 1.1**
while current llama.cpp requires **1.2**. Installing the community BCD Adrenalin 23.9.3 package
(31.0.22011.4008, signed by BootCampDrivers.com) through Device Manager + `setup.exe` and rebooting
unblocks it: the 4 GB card then runs the q4 model at **75 generated tokens/s**, 3.2x the CPU decode
rate. (ROCm 10 still does not list this GPU, Navi 14 / gfx1012.) Full procedure:
`docs/infer/amd-llama-cpp-20261125.md`.

### 8.3 Why we are behind Qwen2.5-1.5B (396 vs 234 keyword; 469 vs 273 semantic)

| | Laniakea-1.5B | Qwen2.5-1.5B |
|---|---|---|
| Pretraining tokens | **36B** (24 tok/param) | **18T** (≈ 500× more) |
| Data | Chinese web/books + books_v5 OCR + math/code, hand-curated, ~23 buckets | web + academic + code + math + **synthetic data filtered by reward models**, multilingual |
| Architecture | d2304 · L28 · h16 · kv4 · ctx 4096 · vocab 65,536 · tied | L28 · GQA 12 Q / 2 KV · ctx up to 128K · larger vocab |
| Post-training | 344k SFT rows (V10) / **36.8k rows (V11)** | SFT + preference optimisation on a much larger instruct set |
| 610 (keyword ruler) | 234 (38%) | 396 (65%) |
| 610 (semantic re-judge, 11-26) | **277** (V11-v2) | **469** |
| **Bench500 semantic (11-30)** | **256 / 500** (305 arm) | **336 / 486** (Qwen answers miss 14 canonical items) |

The gap is **almost entirely tokens and data**, not architecture: the same 28-layer depth and a
comparable width, but 500× less training and no reward-model filtering or synthetic curriculum.
Qwen2.5's own report credits the jump from 7T→18T tokens and specialised code/math experts
([Qwen2.5 Technical Report](https://arxiv.org/html/2412.15115), [model card](https://huggingface.co/Qwen/Qwen2.5-1.5B)).
At 21k tok/s on 2×A800, 18T tokens would take **~27 years** — so "train more" is not a plan at this
budget; the only levers are *better* data and *post-training*.

### 8.4 Deployment: container and Kubernetes (verified on kind)

The repo originally had **no container and no orchestration** — every box is an autodl container
driven by `nohup` + `ssh` + hand-rolled health loops. That is fine for training, but it means the
serving path had never been packaged. On 2026-11-24 it was, and verified on a local **kind v1.37**
cluster (no GPU):

| Piece | What it is | Verified output |
|---|---|---|
| `ops/deploy/Dockerfile.serve` | CPU inference image (~3.4 GB, torch CPU wheel), non-root, `HEALTHCHECK`, model lazy-loaded from `/models` | image builds and loads into kind |
| `ops/deploy/k8s/` | Deployment + Service + ConfigMap + CronJob (health probe) + Job (tokenizer smoke) + kustomization + kind config | `kubectl apply -k` → all six objects created |
| Deployment | `maxUnavailable: 0`, startup/readiness/liveness probes on `/v1/models` | **1/1 Running**, kubelet probes `200 OK` |
| Smoke Job | tokenizer round-trip + `/models` mount | `{"tokenizer_vocab": 65536, "roundtrip_ok": true, "models_dir_exists": true}` |
| CronJob | probes the Service over cluster DNS every 5 min | manually triggered: `{"ok": true, "bytes": 27}` |
| Rolling update | ConfigMap patch + `rollout restart` | new pod Ready **before** old pod terminates; `rollout status` success |

Two defects were found and fixed, and they are exactly what "it built" hides: the first image
omitted `fastapi/uvicorn/pydantic/numpy` and crash-looped with `ModuleNotFoundError`; and while the
service was not yet Ready, the CronJob kept spawning failing probe Jobs (`concurrencyPolicy:
Forbid` prevents concurrency, not retries). **Not verified:** GPU scheduling — `nvidia.com/gpu: 1`
and a PVC checkpoint mount are in the manifests but commented out, since kind has no device plugin.
Runbook: `docs/deploy/k8s.md`.

### 8.5 Who is above us, and what it would take

Small-model board (`docs/bench/board610_small.png`, 42 models, frozen judge v5.6+patch with v5.7 code extraction):

| # | Model | Params | 610 |
|---:|---|---:|---:|
| 1 | Qwen3-1.7B | 1.7B | 404 |
| 2 | Qwen2.5-1.5B-Instruct | 1.5B | 396 |
| 3 | Qwen3.5-0.8B-Instruct | 0.8B | 366 |
| 4 | Qwen2.5-0.5B-Instruct | 0.5B | 355 |
| 5 | Qwen3-0.6B | 0.6B | 354 |
| 6 | MiniCPM-1B-sft | 1B | 325 |
| 7 | MiniCPM4-0.5B | 0.5B | 308 |
| 8 | R1-Distill-7B | 7B | 244 |
| 9 | Hunyuan-0.5B | 0.5B | 259 |
| **10** | **v8.15 (ours)** | 1.5B | **234** |

Realistic ladder to climb, cheapest first:

| Lever | Cost | Expected |
|---|---|---|
| **V11 SFT** (36,759 curated rows incl. 2.5k code + 2.5k tool, 2 epochs) | ¥10–20 | behaviour, not 610; code/tool blocks keep the 25 code + 125 tool items from regressing |
| **Distillation** from the paid answer sheets (GPTC/Claude/Grok on 610 + chat prompts) | API ¥ for more prompts | the only route to Qwen-class knowledge at our token budget |
| **+100B tokens** (36B → 136B) at 21k tok/s | ¥7.3k, ~55 days | largest single gain available here; still 130× below Qwen |
| **Post-training** (SFT → DPO on preference pairs) | ¥100s | +10–20 on format/robotics/empathy, small on knowledge |
| **Architecture** (8K ctx, GQA 16/2, 100k vocab) | rebuild from scratch | neutral-to-positive on 610, expensive |

Honest target: **250–270 on the frozen 610** after V11 + distillation-driven data, i.e. past
Hunyuan-0.5B and R1-Distill-7B, still far below Qwen2.5-1.5B. Getting to 396 needs ~10× the tokens
and a reward-model data pipeline — a different project, not a different recipe.

Where that 250–270 comes from, concretely: **a stronger base** (dedup + filtering on mnbvc/zh_web,
the books/wiki pools expanded, cfe-style low-quality web dropped, then the 93→100% anneal run to
completion) plus **V11 SFT** (36.8k curated rows: a single persona, 3-sentence minimum, letters with
real incidents and length tiers, crisis responses with the 12356 hotline, an error-book from the
arms' own failures) plus **distillation-driven data** (paid frontier answers from the 610 run,
reused as teacher data instead of one-off scores). It is not one big jump — it is the accumulated
trial-and-error of this project finally pointed at the right data.

## 9. Layout

```
config-1_5b.yaml          locked model config (single source of truth)
ops/train/                trainer, sampler, gate, archiver, watcher, per-bucket panel
ops/eval/                 rep_check, val_loss, benches
ops/data/                 bucket cleaning, dedupe, ingest
ops/vlm/                  vision: encoder, projector, LoRA, tiling, mix, acceptance gate
ops/chat/                 serving: constrained decoding, citation, prompt-lookup
docs/                     data / plan / sft / serving / vlm documents
docs/deploy         k8s runbook and verified outputs
paper/                    LaTeX paper + compiled PDF
```

---

## 10. Reproduce

```bash
# consistency: config / trainer / parameter count must agree
python ops/train/_preflight_gate.py --after-stop

# smoke test: 2 cards, compile + DDP + memory + throughput (~5 min)
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py --smoke 200

# main run (v1.0): 36B tokens = 183,105 steps x 196,608
# note: the --out directory keeps its historical name ckpt_31b_v2; it holds this 36B run
# note: --lr 1.6e-4 is the value used since the 11-15 relaunch (plan was 3e-4; the mnbvc bucket
#       swap raised entropy and the loss drifted, so we lowered it deliberately — see section 3)
# note: `_mix_v3_actual.json` is the mix that is ACTUALLY in force (copied from the live process on
#       2026-11-24). `_mix_v3.json` is a later proposal (books 4 / wiki 2 / dialog 2) that the
#       running process does not use — do not reproduce from it.
torchrun --nproc_per_node=2 --master_port=29860 ops/train/_train_1b_v2.py \
  --micro 3 --seq 4096 --accum 8 --tokens 36000000000 \
  --stages 0.75,0.93 --lr 1.6e-4 \
  --mix "$(cat ops/train/_mix_v3_actual.json)" \
  --save-every 500 --log-every 20 \
  --out /root/autodl-tmp/ckpt_31b_v2

# continuation (v2.0): resume from the 93% snapshot (≈step 170,000) for +10-20B
# note: --lr must be passed explicitly — the code default is 3e-4, but this run has used 1.6e-4 and
#       the snapshot is taken before any decay, so resuming at 3e-4 would re-heat the model
# note: the snapshot is written by ops/train/_snapshot93.sh at the first checkpoint ≥ step 170,000
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py \
  --init /root/autodl-tmp/ckpt_31b_v2/resume93/resume93_latest.pt \
  --tokens 15000000000 --micro 3 --seq 4096 --lr 1.6e-4 \
  --out /root/autodl-tmp/ckpt_46b

# vision alignment (single card, projector only)
python ops/vlm/train_align.py --ckpt <sft_I.pt> --steps 3000 --batch 8 --lr 5e-4
```

---

## Licence and notes

Code: MIT. Model weights: released with the run report. The **vision encoder is SigLIP
(Apache-2.0), used frozen** — this project does not claim an end-to-end from-scratch multimodal
model. Data licences are recorded per bucket in `docs/data/`.

> **v7b（2026-11-21）**：75% 基座 + 307,780 条数据、后半程 lr 3e-6；benchmark 按**旧判据**计；英文 150 = {'n': 150, 'ok': 65}。
