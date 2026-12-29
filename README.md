# Laniakea-1.5B

**A 1.51B-parameter decoder-only language model trained from scratch on 2 × A800 (45.8B tokens), Chinese-first, with a custom 65k tokenizer and an audited evaluation ruler.**

![Params](https://img.shields.io/badge/Params-1.51B-blue)
![Tokens](https://img.shields.io/badge/Pretraining-45.8B_tokens-blue)
![Context](https://img.shields.io/badge/Context-4096-9cf)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research_Preview-orange)

[Hugging Face weights](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [中文 README](README.zh.md) · [Technical report (PDF)](paper/paper.pdf) · [Latest SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md) · [Model card](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)

Laniakea-1.5B is a research project about how far a small, fully self-trained language model can go: a custom tokenizer, a 45.8B-token pre-training run, audited data, and an evaluation stack whose ruler is checked before its scores are trusted. It is not a wrapper around Qwen, Llama, or another base model; the weights start from random initialization.

> **Status:** research preview. **SFT-10.2 final** is released on Hugging Face as [`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) — native `Qwen3ForCausalLM`-compatible safetensors, loadable with `AutoModelForCausalLM`, no `trust_remote_code`. The project also has other arms as custom PyTorch checkpoints on the training host (not redistributed); choose by task profile.

V21 code/tool, V21 story, the V22 MoE prototype, the V23 MLP-only experts, the V23 6-expert MoE, the V23 vertical-arithmetic lesson arm, the V23b reasoning retrain, the V23c LoRA-attention arm, V24/V25/V27/V27-2x/V28/V29 from-base SFT arms, V26 from-base LoRA, the V29 MLP-transplant diagnostic, the V30 6-expert MLP-only MoE and the V31/V32 full-parameter arms are internal research arms; they are not part of the Hugging Face release. See [V21 specialist arms](docs/bench/v21-expert-arms-20261227.md), [V22 MoE Phase 1](docs/bench/moe-v22-phase1-20261227.md), [V23 experts](docs/bench/v23-expert-arms-20261227.md), [V23 6-expert MoE](docs/bench/moe-v23-6expert-20261227.md), [V23 vertical-arithmetic lesson](docs/bench/v23-vertical-lesson-20261227.md), [V23b reasoning retrain](docs/bench/v23b-reasoning-retrain-20261228.md), [V23c LoRA attention](docs/bench/v23c-lora-attn-probes-20261228.md), [V24 from-base SFT](docs/bench/v24-frombase-sft-20261228.md), [V25 from-base SFT](docs/bench/v25-frombase-sft-20261228.md), [V26–V28 experts and probes](docs/bench/v26-v28-experts-and-probes-20261228.md), [V29 agent/code expert + agent probe + MLP transplant](docs/bench/v29-agent-code-20261228.md), [V30 MLP-only MoE](docs/bench/v30-moe-20261228.md), [V31/V32 new arms](docs/bench/v31-v32-new-arms-20261228.md), the [610-v2 report](docs/bench/board610-v2-20261228.md) and the data audits ([mixes](docs/bench/data-audit-mixes-20261228.md), [SFT](docs/bench/data-audit-sft-20261228.md), [logic/probes](docs/bench/data-audit-logic-20261228.md), [V31](docs/bench/v31-data-audit-20261228.md)).

## At a glance

| | |
|---|---|
| **Parameters** | 1,513,627,776 |
| **Architecture** | Decoder-only Transformer: `d_model=2304`, 28 layers, 16 attention heads, 4 KV heads (GQA), SwiGLU 5120, RoPE, QK-norm, RMSNorm, tied embeddings |
| **Context** | 4,096 tokens |
| **Tokenizer** | custom BPE, 65,536 tokens |
| **Pre-training** | 45.8B tokens (41.5B main + 4.3B anneal) on 2 × A800 80GB; ~21.6k tokens/s; raw 233k-step base |
| **Knowledge CPT** | V19: +2.5B tokens from raw 233k (step 245,716) |
| **Latest released SFT** | SFT-10.2 final: raw 233k base + 307,680 rows, 6,000 packed steps |
| **Latest internal** | **MLP-only V29 on SFT-10.2 (diagnostic) 610-v2 329/610** (agent 50, code 7, reasoning 40) / probes_v26 **231/600**; V24 from-base SFT 610-v2 325 (base 319) / arith 35 / GSM 34; V21 code/tool 323; V27 320 / arith 36; **V27-2x (data doubled + replay 28%) arith holdout 67/198 (33.8%)**; V28 309 / English probe 44/100; V29 agent/code full-param **318** (agent 43 vs base 48, code 8, probes_v26 220, agent probe 22/61 vs base 24); V26 LoRA 296; V23c arith 40/198; v26 six-probe baselines 191–220/600 (base 219, V21 story 220); **V30 6-expert MLP-only MoE 610-v2 308 (base 319; GSM 20/300; router over-uses V25 and co-selects same-family pairs with lift 3–6×; MLP screening V28 317 / V24 318 / V5 clean 307)**; **V31 knowledge/facts arm 313/610 with knowledge 91/112 (new best; base 83, previous best 89), probes_v26 216, no-Indonesian 312/604**; **V31 English/translation arm 309 (translation 29/37 best-tie, zh↔en 28/31; english 22, probes english 38); V31 logic+math v1 failed (306; logic probe 16; v2 retraining)**; **V32 Agent+Code v2 319 (code 9/25 new best, agent 45, probes_v26 220 with codetool 42 new best, HardBench 26/90, agent probe 22/61) — stronger than V29 but Agent still below base**; **V31 format/instruction arm 316 (fmt 22/35 new best, eq 18/18, probes english 44 best-tie, safety 51; agent 34)**; **V31 logic+math v2 303 (reasoning 37 = base, arith 56/198; logic probe 22, math_extra 20/198)**; **top-1 inference ablation on the V30 router 313/610 (+5 vs top-2 308; reasoning 32→36, creative 11→14, knowledge 83→85; arith 28, agent probe 19/61, suite 25/76) — top-1 still below base 319 and V29-MLP 329, so MLP-only MoE remains non-viable**; **V33 English/translation arm (TowerBlocks-MT zh↔en + WMT multi-domain 7:3, 1600 steps) 305 → DPO (self-generated 6 candidates + COMET-22 top/bottom, 738 pairs, 150 steps) 311 → in-domain DPO2 (120 steps) 313; 610 translation 28→29→30/37 (no-Indonesian 29/31, first > V31 29); WMT23 held-out (200 sentences, unseen) COMET base 0.558 → V31 0.686 → V33 0.716 → V33-DPO 0.734 with chrF/BLEU up — the 610 37-item keyword translation judge under-reports real translation gains; agent 32 (base 48) → translation leg only**; **V34 English-patch separate small arm (BT 613 rows 95% real + 5% random, COMET round-trip + chrF filtered; general English 11,302 rows; 0.45M tokens ≈1/3 of V33, 450 steps) 299, 610 english 26 (V31 22, base 24; ties V28 best), probes english 43; translation 23**; **V35 algebra/geometry arm (Chinese Reasoning v1; audit: 10,140 rows contain only 3,154 unique questions; geometry 176, probability 98, logic 4) 309, math_extra 18/198 (base 27), arith 22, Chinese holdout 17/402 unique (4.2%) → failed**; **judge_v6 audit (v5 kept; translation keyword fixes + tool date/numeric arg fixes; 37 arms rescored): base 314, V29-MLP 326, V33-DPO2 313, V35 307, V36 275, V37 soup_all 333 (new best), soup_core 325, ties5 323; translation drops (base 28→21, V31 29→27, V33 28→27, DPO 29→28, DPO2 30→29), agent +1–3; COMET-22 on 610 translation: base 0.736, V31 0.849, V33 0.862, DPO 0.863, DPO2 0.871**; **V36 logic RLVR (SynLogic + Enigmata GRPO; 150 steps) 281 (base 319), probes 192 (logic 21 vs base 33), training stalled (used 7/8→0–1/8; reward 0.222→0.409→~0.30) → negative result**; **Four rulers on the same 610-v2 answers (2026-12-29): rule v5/v6 base 319/314, soup_all 337/333; hybrid-historical semantic (old leaderboard protocol) base 341, soup_all 357, V29-MLP 352, soup_core 346, ties5 345, V32 340, V34 325, V35 330, V36 300; independent historical-rubric all-item base 233, V32/ties5 262, soup_all 254, V36 222; independent strict 0/1 all-item (lower bound) base 208, V32 243, soup_all 230, V36 205. 610-v2 replaced 140 domain-knowledge items (base 84/140) with 140 general items (base 69/140; 65 reasoning / 25 common-sense knowledge / 20 format / 15 safety / 8 English / 7 translation), accounting for base 334→319; 208 is not the old leaderboard semantic score. V32's +35 is specific to the independent strict ruler (hybrid 340≈base 341); soup_all beats base under all four rulers and is best under rule and hybrid; V36 is below base under all semantic rulers. Weight merge: soup_all 337/333 rule, 357 hybrid, 254 independent-historical, 230 independent-strict; soup_core 326/325/346/250/226; ties5 321/323/345/262/227; switching oracle 367 rule / 280 strict-independent (6 experts 358/267); weight merging + switching first, LoRA-attention experts not first** (research; not released) |
| **Languages** | Chinese-first with English; some multilingual material appears in evaluation and SFT data |
| **Release** | SFT-10.2 final on [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) (`model.safetensors` + Qwen3-compatible config/tokenizer, MIT); other arms are custom `.pt` checkpoints on the training host (V21/V22 are internal only) |

## Model family: which checkpoint for what?

| Arm | Best suited for | Headline result |
|---|---|---|
| **V22 MoE** (internal) | Research prototype: 4 same-base experts, top-2 router | 610 rule **341**; HardBench v1 27/90; story probe creative 182 chars; **not yet an expert superposition** |
| **V21 code/tool** (internal) | Code / tool-calling specialist | 610 rule **339**; HardBench v1 **33/90**; code **21/30**; tool arith **26/30**, table **10/10** |
| **V21 story** (internal) | Short/medium story specialist; current story candidate | 610 rule **337**; creative **14/30**; 30-probe creative 268 chars; long-form still weak |
| **SFT-10.2 final** | Released general baseline; broad agent / reasoning profile | **610 rule: 334 / 610 (54.8%)**; Hugging Face release |
| **V5 clean** | Short-answer / compliance reference; older semantic ruler and creative/code baseline | 610 rule **330** / older semantic **361**; pilot-50 **24/50** |
| **V19 SFT-2** | Knowledge-CPT SFT baseline | 610 rule: **311 / 610** |
| **V11 HardBench** | Older code / tool-calling arm | HardBench v1 **37/90**; 610 rule 317 / older semantic 348 |
| **V7d** | Older story arm | Story judge **1.20/5**; superseded by V21 story |

The arms were trained for different objectives and are not one scoreboard. **V5 clean's older semantic 361 and the rule scores above are different rulers and must not be subtracted from each other; the same applies to every rule/semantic pair.** The V21/V22 arms are internal research checkpoints; only **SFT-10.2 final** is packaged on Hugging Face. The other arms are custom PyTorch checkpoints (`model` state_dict + `meta`) or, for V22, a Qwen3-MoE directory on the training host, not redistributed.

## V21 specialist arms and V22 MoE (internal)

The post-SFT-10 work moved from one general SFT arm to domain-specialised arms and a first MoE prototype. All use the same raw 233k base; they are not released on Hugging Face.

| Arm | 610 rule | Specialist evaluation |
|---|---:|---|
| **V22 MoE** | **341** | HardBench v1 27/90; story probe creative 182 chars |
| **V21 code/tool** | 339 | HardBench v1 **33/90**; HardBench-code **21/30**; tool arith **26/30**, table **10/10** |
| **V21 story** | 337 | creative 14/30; 30-probe creative 268 chars |
| SFT-10.2 final (released) | 334 | general baseline |
| V5 clean | 330 | creative 18/30 |

- **V21 code/tool** is the current code/tool arm: 610 339 and HardBench 33/90. Against V20 code/tool it gains 14 HardBench items, 19 code items and 26 tool-arith items; against V11 it trades 4 HardBench items for a much stronger 610 (339 vs 317), code (21/30 vs 8/30) and tool arith (26/30 vs 22/30).
- **V21 story** improves short/medium stories: 30-probe creative average rose from 143 chars (SFT-10.2) to 268, and creative is 14/30. Long-form remains weak (raw long probes 583/259/496 chars; Q&A 198/675/756), and 3 of 10 creative probe answers are under 120 chars.
- **V22 MoE** is a 4-expert same-base prototype: shared SFT-10.2 attention/embedding/norm; expert MLPs from SFT-10.2, V5 clean, V21 code/tool and V21 story; top-2 router; 4.49B total parameters (2 experts active per token). Initial router 610 = 335; after 3,000 router-only steps = **341**. It still loses specialist strengths: HardBench 27/90 (V21 code/tool 33) and story creative 182 (V21 story 268). The top-1 inference diagnostic did not help (HardBench 27/90; creative 156). **It is a slightly stronger general mixture, not an expert superposition.** Router training shifts code/tool toward expert 2 and story toward expert 3, but expert 3 is also used heavily for general data and expert 1 (V5 clean) remains weak. Details: [V21 arms](docs/bench/v21-expert-arms-20261227.md) · [V21 story samples](docs/bench/v21-story-examples-20261227.md) · [V22 MoE Phase 1](docs/bench/moe-v22-phase1-20261227.md).

### V23 MLP-only experts and 6-expert MoE (internal, negative result)

- Two same-base experts were trained MLP-only from SFT-10.2 (attention/embedding/norm frozen; 990,904,320 / 1,513,627,776 parameters trainable, 84 tensors): reasoning/arithmetic (3,000 steps) and English/translation (2,000 steps), lr 4e-7. Their MLP weights moved only 0.14%/0.16% (relative L2); attention/embedding changed by 0. 610 **332 / 330**, HardBench v1 28/90 and 27/90, expert suite 24/76 and 25/76 vs base 25/76: no specialist gain. Arithmetic holdout is 25/198 (base 27/198) after fixing the extractor that previously read echoed operands as answers; see the [V23 expert report](docs/bench/v23-expert-arms-20261227.md) and the [vertical-arithmetic lesson report](docs/bench/v23-vertical-lesson-20261227.md). Data mix, quality gate and the audit of the unreliable Qwen-7B teacher are in the expert report.
- A 6-expert MoE (4 V22 experts + the two V23 MLP-only experts) with random gate `N(0,0.02)`, `aux=0.02`, top-2 and 6,000 router-only steps: **610 335** (V22 341; within ruler noise), no dead experts, near-uniform load (fixed-sample top-k share e0–e5 0.178/0.133/0.122/0.254/0.155/0.158) with modest domain routing (code/tool→e2, story/creative→e3, reasoning→e4, English→e5). A 1,000-step low-LR partial-unfreeze joint fine-tune (all attention + last 2 layers + routers; 0.797B trainable) reached **610 339** (+4, within noise); HardBench and the expert suite were unchanged; after the extractor fix, GSM8K-CN is 21 → 18/300 and arithmetic holdout stays 25/198. Details: [V23 6-expert MoE report](docs/bench/moe-v23-6expert-20261227.md).
- A vertical-arithmetic lesson arm continued from the reasoning expert: `scratch_vertical` (9,783 rows, 8 operations, digit-by-digit carry/borrow templates) + 30% SFT-10.2 replay, MLP-only, lr 2e-6, 1,500 steps. Its MLP weights moved 0.343% (relative L2); attention/embedding stayed frozen. It learned the column template inside the trained ranges — arithmetic-holdout addition **7/33** (starting expert 1/33, base 0/33) — but overall 610 **336** (+4, noise), arithmetic holdout **21/198** (starting expert 28/198 with ban=0), HardBench 23/90 (28), GSM8K-CN 27/300 (23), expert suite 25/76 (24). Coverage gaps (4-digit subtraction, 2×3 multiplication, 4–5 digit division, mixed multi-step, word problems) explain why only addition transferred. Details: [vertical-arithmetic lesson report](docs/bench/v23-vertical-lesson-20261227.md).
- **V23b reasoning retrain (MLP-only, lr 2e-6, 1,500 steps)** tested two hypotheses. Arm A (original reasoning mix) reached 610 **339**, arithmetic holdout 30/198, HardBench 26/90, GSM8K-CN 19/300, expert suite 24/76. Arm B (same plus a new `scratch_vertical_v2` bucket — 6,375 generated rows covering 4-digit add/sub, 2×3/3×3 multiplication, 4–5 digit division with remainders, mixed multi-step and word problems — at 22% of domain / 15.4% of total tokens) reached 610 **340**, arithmetic holdout 30/198, HardBench 26/90, **GSM8K-CN 30/300** and expert suite 26/76. MLP rel L2 was 0.264%/0.289%; attention/embedding stayed frozen. Higher lr alone did not fix arithmetic; the broader mix helped word-problem-style evals slightly but not multi-digit arithmetic. Details: [V23b report](docs/bench/v23b-reasoning-retrain-20261228.md).
- **V23c (MLP + LoRA attention from SFT-10.2)**: rank-8 LoRA (alpha 16, lr 1e-4) on q/k/v/o of all 28 layers plus full MLP training (lr 2e-6), 1,500 steps on the V23b mix; trainable 994,258,944 (MLP 990,904,320 + LoRA 3,354,624), 23m42s, final loss 1.2647. MLP rel L2 0.242%; **112 attention tensors changed** (embedding/norm unchanged). Arithmetic holdout **40/198 (20.2%)** — best in this line (base 27, V23b B 30, V23 reasoning 28) — but 610-v2 **313** vs base 319 / B 317 / V23 reasoning 314, HardBench 26/90 (arith 7/30), GSM8K-CN 27/300, expert suite 24/76: an arithmetic signal, no general gain; reasoning/translation/English traded down. Details: [V23c report](docs/bench/v23c-lora-attn-probes-20261228.md).
- **610-v2** replaces the 140 professional `domain` items with 140 fresh general-capability items (`docs/bench/general140_v24.jsonl`: arithmetic 30, logic 20, code reading 15, instruction/format 20, English 8, translation 7, safety 15, general knowledge 25; 610 = 610-core 470 + general140). Reference answers pass `judge_v5` 140/140; empty/fake answers pass 0; zero overlap with training and eval sets. On 610-v2: V24 from-base **325**, base **319**, V23b B 317, V23 reasoning 314, V23c 313. v1 and v2 are not comparable. Details: [610-v2 report](docs/bench/board610-v2-20261228.md).
- **V24 (from raw 233k base, full-parameter SFT)**: 137,239 rows / 20.85M tokens (all gated reasoning rows 90,375 / 14.66M = 70.3% + 29.7% SFT-10.2 replay), 5,000 steps ≈ 0.98 epoch, lr 1e-6, warmup 150, 78m22s, final loss 1.5428. Weight diff vs raw base: MLP 0.421%, attention 0.549%, embedding 2.708% (all parameters changed). Results: 610-v2 **325** (highest of five arms), arithmetic holdout **35/198**, HardBench 27/90 (arith 8/30), GSM8K-CN **34/300** (best measured), expert suite 26/76. A viable from-base recipe, but still not a strong specialist and below V23c on arithmetic holdout; story probe fell (25 vs base 33, probably because the replay excluded e_creative). Details: [V24 report](docs/bench/v24-frombase-sft-20261228.md).
- **V25 (from-base full-parameter, arithmetic-heavy + creative replay)**: 86,357 rows / 11.25M tokens (arithmetic bucket 3.54M = 45% of domain; replay 30% including creative), 3,300 steps, 51m57s, final loss 1.3980. Results: 610-v2 315, arith holdout 34/198, HardBench 29/90, GSM 38/300 (best measured), suite 25/76, v25 probes 143/360 (best of 10 arms). Arithmetic share rose from 16.7% to 31.5% of total tokens but arith holdout did not move (35→34). [V25 report](docs/bench/v25-frombase-sft-20261228.md).
- **V26 (from-base MLP + LoRA attention, V25 data)**: rank-8 LoRA on q/k/v/o + full MLP, 3,300 steps, 51m07s; weight diff vs raw: MLP 0.255%, attention 4.326%, embedding 0. Results: arith holdout 36/198, 610-v2 296, HardBench 24/90, GSM 19/300, suite 23/76, v26 probes 211/600 — from-base LoRA does not match full-parameter SFT.
- **V27 / V27-2x (arith + logic = 80% of total tokens)**: V27 92,598 rows / 7.66M tokens (1,900 steps, 30m) gives arith holdout 36/198, 610-v2 320; **V27-2x** (data doubled: 163,484 rows / 15.27M = logic 80k + new vertical v3 12,750 rows, replay 28% with all buckets, 3,750 steps, 59m) gives **arith holdout 67/198 (33.8%)** (+40 vs base, +27 vs V23c) — the first wide specialist gain — with 610-v2 310, HardBench 29/90, GSM 32/300, suite 23/76, v26 probes 201/600 (no general gain, mild forgetting: agent 38 vs base 48). Logic probe did not improve (27–28 vs base 33; likely train/eval answer-format mismatch). [V26–V28 report](docs/bench/v26-v28-experts-and-probes-20261228.md).
- **V28 (English + translation = 80%, 79,320 rows / 3.66M, 900 steps)**: English probe 44/100 (best across arms), translation 610 dim 27, but 610-v2 309, HardBench 20/90, GSM 26/300, suite 21/76; agent 33 vs base 48 (−15) — the targeted English gain is small and general erosion larger.
- **Six expert-direction probes v26** (600 items, 100 per subject, `docs/bench/expert_probes_v26/`): rule-scored; v25's 360 items are a subset (v26 subset scores reproduce v25 exactly for all 10 old arms). 14-arm baselines (total /600): V21 story 220, base 219, V25/V28 213, V26/V23c 211, V23 English/V24 210, V23 reasoning 208, V23b A/B 202, V27-2x 201, V27 200, V21 code/tool 191. Best per subject: arith 7 (V27), logic 33 (base/V21 story), English 44 (V28), code/tool 41 (V26/V21 code/tool), story 56 (V21 story), safety 65 (V27). Caveats: 3 duplicate pairs (597 unique), 6 logic items shared with general140; no arm clearly beats base across its target subjects.
- **V26–V28 audits (2026-12-28)**: mixes 0 mismatch vs summary; SFT recipe GO (loss mask / block-diagonal packing / tokenizer / seed verified); logic data GO after fixes (truth premise, conditional/syllogism fixes, stem-level exact/near dedupe). Remaining caveats: 8.78% grammar noise in logic data, 2 arith same-formula items (ar3-080/085), v26 3 duplicate pairs, bare-train vs wrapped-eval prompt format, V27 80% is token-position share (answer-token 73.6%). Reports: [mixes](docs/bench/data-audit-mixes-20261228.md), [SFT](docs/bench/data-audit-sft-20261228.md), [logic](docs/bench/data-audit-logic-20261228.md). Cleaned ~173G of obsolete 002 checkpoints/corpora (409G→236G used; `/root/_dl/cleanup_20261228.log`); ~250G free.
- **V29 (Agent/tool-calling + code expert, from raw base, 75,573 rows / 16.39M tokens, 4,000 steps, 63m, final loss 1.8528)**: domain 72.4% (codetool_v1 6.24M, code_exec_v11 3.22M, **DSH session excerpts 1.48M / 2,520 rows**, ...), replay 27.6%. Results: 610-v2 **318** / agent (tool_125) **43** (base 48) / code **8** (base 2) / reasoning 39; HardBench 14/90; GSM 28/300; suite **27/76**; probes_v26 **220/600** (codetool 41, safety 62); arith 27/198; **61-item multi-step agent probe v2: 22/61** (base 24, V5 clean 24, V23c 23, V21 story 23, V24–V27 20) — **not an Agent specialist win**. The probe v1 scorer had a multi-JSON parsing bug and two prompt bugs (fixed; see report §2.5); 610-v2's judge was already tolerant. [V29 report](docs/bench/v29-agent-code-20261228.md).
- **MLP-transplant MoE diagnostic**: SFT-10.2 attention/embedding + **V29 MLP** → 610-v2 **329/610 (best overall)** / probes_v26 **231/600** / agent probe 24/61 → **V29 MLP is a viable shared-attention MLP expert candidate**; **V27-2x MLP + SFT-10.2 → arith 13/198** (vs 67 full-param) → arithmetic skill is not in the MLP. Only 84 MLP tensors copied; see report §2.6.
- **V30 6-expert MLP-only MoE (top-2, SFT-10.2 shared attention) failed**: 610-v2 **308** (base 319), GSM 20/300, reasoning 32, agent 44; the router over-uses V25 (top-2 26.4%) and co-selects same-family pairs (lift 3–6×); MLP screening: V28 MLP 317 (english 25 vs 26, translation 26 vs 27), V24 MLP 318 (knowledge 81 vs 89), V5 clean MLP 307 (knowledge 82 vs 89) → specialist skills are not in the MLP. **V31/V32 therefore go back to full-parameter arms from raw base (V27-2x recipe: ~1 epoch, domain 72–76% / replay 24–28%)**: English/translation, knowledge/facts (audited), format/instruction, logic+reasoning (with algebra/geometry/units) and a stronger Agent+Code v2. Merging, if revisited, needs LoRA-attention experts or full-parameter experts / weight merging — not MLP-only.
- **V33/V34 English arms (2026-12-29)**: [V33/V34 report](docs/bench/v33-v34-english-20261229.md). V33 translation arm: TowerBlocks-MT zh↔en (18,987 rows = all of its zh↔en; the full 156,287 rows are 10 language pairs) + WMT multi-domain zh↔en 7:3 → 25,345 rows / 1.34M tokens + replay 28%, 1600 steps; SFT 305 → DPO 311 → in-domain DPO2 313; translation 28→29→30/37 (v5 rule judge). **WMT23 held-out** COMET 0.558 (base) → 0.686 (V31) → 0.716 (V33 SFT) → 0.734 (DPO). **V34 English patch** is a separate small arm (BT + general English, 0.45M tokens, 450 steps): 299, english 26, probes english 43; target 28+ **not reached**.
- **V35 algebra/geometry arm (2026-12-29)**: [V35/V36 report](docs/bench/v35-v36-math-logic-20261229.md). Chinese Reasoning v1 + math_extra (64.2/35.8 of a 6.0M domain, replay 28%, 2040 steps) → 309; **math_extra 18/198 (base 27)**, arith 22/198, Chinese holdout 17/402 unique (4.2%); dataset audit: 10,140 rows = 3,154 unique prompts (geometry 176, probability 98, logic 4). **Failed** as a math expert arm; don't scale template-duplicate long-solution SFT.
- **V36 logic RLVR (2026-12-29)**: [V35/V36 report](docs/bench/v35-v36-math-logic-20261229.md). SynLogic easy/hard + Enigmata → 5,047-prompt pool (zh 2,999 / en 2,048) and 970 validation items; rule reward (no LLM judge; covers SynLogic easy 27/27, hard 34/35, Enigmata 27/39 types; gold self-check 100%). Base policy/ref, 150 GRPO steps (8 prompts × G8 × max-new 256, micro-batch 2, lr 1e-6, KL 0.001) → **610 281** (agent 30, english 16, safety 39, knowledge 78, reasoning 33), probes **192** (logic **21** vs base 33), logic RLVR 300 **6/300 = 2.0% vs base 6/300 = 2.0%**; `used` fell 7/8→0–1/8 and reward 0.222→0.409→~0.30 → **negative result**: general regression + zero-variance stall. A short RLVR run is not a free logic win.
- **Four rulers / semantic audit (2026-12-29)**: [ruler decomposition](docs/bench/ruler-decomposition-20261229.md), [semantic judge](docs/bench/semantic-judge-20261229.md). 610-v2 swaps **140 domain-knowledge items** (base 84/140) for 140 general items (base 69/140: 65 reasoning, 25 common-sense knowledge, 20 format, 15 safety, 8 English, 7 translation) vs 610-v1; this accounts for base 334→319 (old 334 not comparable). On the same 610-v2 answers: **rule v5/v6** base 319/314; **hybrid-historical semantic** (old leaderboard protocol: keep rule passes, rejudge only rule failures) base **341**, soup_all **357**, V29-MLP 352, soup_core 346, ties5 345, V32 340, V34 325, V35 330, V36 300; **independent historical-rubric rejudge of all 610 items** base 233, V32/ties5 262, soup_all 254, V36 222; **independent strict 0/1 rejudge of all items** (lower bound; partial=0, truncation) base **208**, V32 **243**, soup_all 230, V36 205. → 208 is NOT the old leaderboard semantic score and does not mean regression; old “semantic rejudge” numbers (246→277, 468→541) were hybrid upgrades. On general140 alone (rule v5) base is 69/140, V33-DPO 76 (best), soup_all 72 and V32 64: the total and the general slice disagree, and narrow math/logic arms do not transfer (V31 logic+math v2 arithmetic 2/20). The 140-item gaps are directional only. Under rule v5/v6 the V31–V36 single experts did not beat base, but V37 soup_all does (337/333 vs 319/314); under hybrid-historical soup_all (357), V29-MLP (352), soup_core (346) and ties5 (345) exceed base 341 while V32 (340) is ≈ base; under independent strict V32 (243, +35) leads. Report rule + hybrid (old-comparable) + independent semantics + task-specific metrics.
- **V37 expert combination (2026-12-29)**: [V37 report](docs/bench/v37-expert-combination-20261229.md). Weight merging works on the new 1.5B full-parameter arms (contrary to the old 250M/336M result): **soup_all = 0.40 base + 0.12 each of V31 knowledge/V31 format/V32 Agent+Code/V33-DPO2/V34 English patch → 337 rule v5 / 333 v6 / 357 hybrid-historical / 254 independent-historical / 230 independent-strict** (rule/hybrid new best; base 319/314/341/233/208); **soup_core = 0.50 base + 1/6 of knowledge/format/Agent+Code → 326/325/346/250/226**; **TIES v2 (trim 0.2) → 321/323/345/262/227**, below the soups under rule/hybrid. Rule v6: soup_all 333, soup_core 325, ties5 323 (base 314). Task-vector cosines are all positive 0.53–0.98 (translation vs English patch 0.976 → nearly redundant), so TIES has little sign conflict to resolve. Oracle per-dimension switching: **367 rule / 280 independent-strict** for all arms, **358/267** with six full-parameter experts. Recommendation: weight merging first for one deployable model, full-parameter expert switching second (needs a router); LoRA-attention experts not first (V23c 313 < base 319; V26 296).
- **judge_v6 audit (2026-12-29)**: [audit](docs/bench/judge-v6-audit-20261229.md). `dist/judge_v6` (v5 kept) fixes translation keyword bugs (multi-word keywords, short-answer tolerance, alias/subsequence) and tool arg parsing (date whitespace, numeric exact matching); 37 arms rescored: base 319→314, V29-MLP 329→326, V33-DPO2 313→313, V34 299→300; translation drops (base 28→21, V31 29→27, V33 28→27, DPO 29→28, DPO2 30→29), agent +1–3. COMET-22 610 translation: base 0.736 / V31 0.849 / V33 0.862 / DPO 0.863 / DPO2 0.871 (non-Indo 0.781→0.920); **use COMET/WMT23 as the translation signal, 610 keyword translation as a coarse monitor only**.

## SFT-10 lineage results

| Model | 610 (`judge_v5`) |
|---|---:|
| V5 clean | 330 |
| SFT-10 final | 327 |
| SFT-10.1 best (step 1200) | 331 |
| SFT-10.2 step 1000 | 326 |
| **SFT-10.2 final (step 6000)** | **334** |

SFT-10.2 final was the top point estimate within the SFT-10 lineage: **+4 items over V5 clean**. The paired difference is 54 SFT-only versus 50 V5-only wins, exact McNemar **p = 0.769** — a new best point estimate at the time, not a statistically decisive or all-dimension win.

Against V5 clean, SFT-10.2 final gains most on **agent (+7)**, **reasoning (+3)** and **translation (+2)**, and loses most on **creative (−5)**, **code (−2)**, **safety (−2)** and **knowledge (−2)**. The two models are therefore useful for different things:

- **SFT-10.2 final** — the released general baseline and the SFT-10 lineage candidate for agentic, reasoning-heavy and translation tasks.
- **V5 clean** — the better short-answer/compliance and creative baseline; it still wins the creative dimension (18/30 vs 13/30) and keeps the old semantic score.

External benchmarks and quick benchmark subsets are deliberately not repeated here; these SFT-10 results and caveats are in the [technical report](paper/paper.pdf) and [SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md).

## Training

### Pre-training and knowledge CPT

- **Pre-training:** 45.8B tokens on 2 × A800 80GB (41.5B main run + 4.3B anneal tail), roughly 21.6k tokens/s, ending at the raw 233k-step base.
- **V19 knowledge CPT:** +2.5B tokens from the raw 233k base (step 245,716): 1.664B new tokens (reasoning 698.8M, English 467.8M, filtered Chinese encyclopedia 497.4M) plus 0.836B clean old core. Every profile stays below one pass.
- **V19 SFT-2:** two-stage SFT (201,257 general rows, then 12,977 official-format MCQ rows) is the knowledge-oriented SFT baseline. External evaluation remains a documented weak point rather than a headline.

### SFT-10.2 final

- **Data:** 307,680 rows / 248,182 unique prompts / 52.38M tokens. Mixture: cleaned SFT-10 base 223,530 rows (already includes one copy of `e_creative`, 10,194 rows) + the previously omitted E safety/EQ set 24,652 rows ×3 + one further `e_creative` copy (10,194 rows) = 307,680. Old low-quality safety/empathy buckets and name/persona-tagged rows were removed; two known near-paraphrase replay prompts were dropped.
- **Optimisation:** raw 233k init; 6,000 packed steps, batch 2 × 2048, lr 1e-6, 100-step warmup, block-diagonal attention mask, no replacement; final loss 1.9589.
- **No bad-answer SFT, correction-pair SFT or DPO** was used.
- **Checkpoint:** `<CKPT_DIR>/ckpt_sft_v102_full.pt`
- **Training data:** `<CKPT_DIR>/sft_v20/sft10_2_full_mix_v1.jsonl`

SFT-10.1 was a targeted repair from SFT-10 step 8000 (62,648 rows, 2,357 steps, lr 3e-7). It reached 610 = 331 at step 1200 but did not recover the broader evaluation profile, so it was not adopted. Details are in the [SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md).

### V21 specialist arms (internal)

- **V21 code/tool:** initialized from V20 code/tool (raw 233k lineage). Data: 15,035 rows / 1.39M token positions: 50% strict arith/table/calc/tool/one-line-Python, 30% SFT-10.2 replay, 20% original code/tool replay; 21 generated rows overlapping HardBench v1 prompts were removed. 2,000 steps, batch 2 × 2048, lr 5e-7, warmup 100, no replacement; final loss 1.5538.
- **V21 story:** initialized from SFT-10.2 final. Data: 15,022 rows / 4.36M positions: 70% story (5,186 rows; long/medium fiction ≈63% of story tokens) + 30% general/safety/agent replay. 3,000 steps, batch 1 × 4096, lr 3e-7, warmup 100, no replacement; final loss 2.1617.

### V22 MoE Phase 1 (internal)

- 4 experts, shared SFT-10.2 attention / embedding / norms; expert MLPs from SFT-10.2, V5 clean, V21 code/tool and V21 story.
- Top-2 router, `norm_topk_prob=True`, aux-loss coefficient 0.01, gate initialized `N(0, 0.02)`, 4.49B total parameters.
- Top-1 was used only as an inference diagnostic, never as a training configuration: with `norm_topk_prob=True`, a single selected weight normalizes to 1 and the gate loses the task-aware gradient through the expert weight.
- Router-only training: 3,000 steps, batch 4 × 2048, lr 1e-3, on 4M token positions (general 35%, code/tool 25%, story 25%, creative 15%). All shared/expert weights frozen; only 258,048 gate parameters trained.
- Initial router 610 = 335; after gate training = 341. See the [V22 MoE report](docs/bench/moe-v22-phase1-20261227.md) for results, routing analysis and negative results.

## Compute and architecture budget

### Exact parameter count

| Component | Parameters |
|---|---:|
| Token embedding (65,536 × 2,304) | 150,994,944 |
| Per layer: Q/O projections (2 × 2,304 × 2,304) | 10,616,832 |
| Per layer: K/V projections (2 × 576 × 2,304; 4 KV heads × 144) | 2,654,208 |
| Per layer: QK-norm (2 × 144) | 288 |
| Per layer: SwiGLU gate/up/down (3 × 5,120 × 2,304) | 35,389,440 |
| Per layer: two RMSNorm gains (2 × 2,304) | 4,608 |
| **Per-layer total** | **48,665,376** |
| 28 decoder layers | 1,362,630,528 |
| Final RMSNorm | 2,304 |
| Tied LM head | 0 (shares the embedding) |
| **Total** | **1,513,627,776** |

The sum reconciles exactly to the reported parameter count; there is no unexplained remainder.

### Tokens, time and hardware

- **Tokens:** 45.8B (41.5B main + 4.3B anneal). The 20×N rule of thumb is ≈30.3B for 1.51B parameters, so this is ≈1.5× over-trained — a deliberate small-model trade-off for cheaper inference.
- **Throughput and implied time:** at the reported ~21.6k tokens/s, 45.8B tokens implies ≈24.5 days of pure training at that average; this is an arithmetic estimate from throughput, not a measured wall-clock.
- **Implied MFU (estimate):** with the common ≈6N FLOPs-per-token approximation for dense training, 21.6k tokens/s corresponds to ≈196 TFLOP/s of model math; against the ≈2 × 312 TFLOP/s bf16 peak this is ≈31% model-FLOPs utilization (MFU). This is an estimate from throughput, not a logged metric, and it ignores attention and other non-6N FLOPs.
- **Hardware and parallelism:** the documented run is 2 × A800 80GB. The checked-in pretraining entry point is a two-process DDP run (`torchrun --nproc_per_node=2`) using fused AdamW; it is not a ZeRO/TP/PP configuration. A precise per-GPU peak-memory breakdown is not recorded in this README.
- **Memory (estimate):** bf16 weights + gradients for 1.51B parameters are ≈6.1GB per rank; AdamW moments at fp32 would add ≈12.1GB. Exact optimizer-state dtype and measured per-GPU peak are not recorded here; the run is documented as 2 × A800 80GB.
- **Checkpoints:** pretraining checkpoints are full-training-state files (model + optimizer + step + tokens-seen); the raw 233k state is ≈16.9 GB, which is what lets CPT resume from step 245,716. SFT checkpoints are model-only for inference.
- **KV cache (GQA):** at 4,096 tokens and bf16, the K/V cache is ≈0.25 GiB per sequence with 4 KV heads, versus ≈1.0 GiB with 16 KV heads (ignoring allocator overhead).
- **Architecture choices:** QK-norm on q/k is a long-run stability guard for 233k-step training; tied embeddings share the 65,536 × 2,304 output/input matrix (single count above); the custom 65k BPE is Chinese-first, and no chat template is shipped — use `问：…\n答：`.

### Stability and data discipline

- Packed SFT uses block-diagonal attention masks and no-replacement sampling; QK-norm is enabled.
- V19 CPT keeps every profile below one pass; SFT-10.2 removed low-quality safety/empathy buckets, name/persona rows and two known near-paraphrase replay prompts.
- Negative results are kept in this README: SFT-10.1 reached 331/610 at step 1200 but was not adopted; V7d story is 1.20/5; V22 MoE loses specialist strengths; top-1 inference did not help.
- Fault-domain and NCCL incident history is in the archived run log, not summarized here.

### Deduplication and PII

- **MinHash / near-duplicate:** the corpus tooling uses document-level MinHash over token 5-grams (32 permutations, 16 bands × 2 rows) plus LSH and union-find, writing per-profile `dedup_keep.npy`; the archived v21 ledger records 35/35 profiles processed, with large drops in code and law profiles. Several SFT builders and audits also use MinHash/LSH for near-duplicate prompts and answers. Coverage is not universal: some sources use exact hashes only (e.g. OpenMathReasoning problem dedup), and residual near-duplicate risk is audited per dataset.
- **PII / secrets:** document-level cleaning drops texts containing phone numbers, 18-digit IDs, emails, or QQ/WeChat contact details; the agent-log builder regex-redacts HF/API/GH/AWS/GCP/Slack tokens, private keys, passwords, phone, ID card and email; the RAG builder uses the same name/amount redaction rules. Audits removed the CWT/law source from V19 CPT because sampled court documents contained personal data. These are regex/rule-based filters, not a full NER model: recall is not guaranteed, and audits still flag residual informal PII in some web/legal text. See [dedup tool](ops/corpus/_dedup_profile_gpu.py), [PII cleaner](ops/corpus/_clean_bins.py), [agent-log redactor](ops/corpus/_build_dsh_agent_logs.py) and [v21 ledger](docs/_archive-20261123/v21-配额与掩码-30B.md).

## Strengths and limits

**What it is good at**

- **V21 code/tool** is the current code/tool specialist: 610 339; HardBench v1 33/90; code 21/30; tool arith 26/30 and table 10/10.
- **V21 story** is the current story candidate for short/medium stories: 610 337; 30-probe creative average 268 chars, up from 143 for SFT-10.2.
- **SFT-10.2 final** remains the released general baseline; **V5 clean** is the short-answer/compliance and creative reference.
- **V22 MoE** posts the highest internal 610 point estimate (341) and improves some general dimensions (reasoning 21/47), but see the limits below.

**What it is not good at yet**

- **Long-form story.** V21 story improves short/medium stories, but raw long probes are 583/259/496 chars and Q&A long probes 198/675/756; 3 of 10 creative probe answers are under 120 chars. It is not yet a reliable 2,000+ character story model. V7d is weaker (1.20/5).
- **Strong reasoning or arithmetic.** HardBench arith tops out at 12/30 and table at 5/20; 610 reasoning tops out at 21/47. The first V23 MLP-only reasoning/arithmetic expert (610 332; reasoning 17/47; arithmetic holdout 25/198 vs base 27/198, after the extractor fix) did not exceed the SFT-10.2 base, and external benchmarks remain weak.
- **English and translation.** The best single arm reaches 610 English 24/30 and translation 20-22/30; V22 MoE drops English to 19/30. The V23 MLP-only English/translation expert reached 19/30 and 18/30 and did not improve on the base; there is no reliable dedicated English/translation expert yet.
- **MoE is not yet an expert superposition.** V22 MoE is 341 vs V21 code/tool 339, but HardBench is 27/90 vs 33/90 and the story probe is 182 vs 268 chars. Top-1 inference did not help (HardBench 27/90, creative 156). The gate learns domain biases but mixing and the shared attention dilute specialist strengths. The V23 6-expert MoE with two near-base MLP-only experts reached 335 (after partial joint fine-tune 339), below V22's 341; its gate is stable (no dead experts) but the new experts add no capability.
- **Code / precise instruction following.** V21 code/tool reaches 8/25 on 610 and 21/30 on HardBench-code, but this is still a 1.5B model and far from closed-model parity.
- **Statistical certainty.** The historical SFT-10.2 +4 edge over V5 clean is within noise (p = 0.769); the 2-4 item edges among V21/V22 arms are also within the ruler's noise. No new significance claim is made.
- **Product safety.** No red-team has been done; the Hugging Face export is a research-preview checkpoint, not a safety-reviewed release. V22 MoE safety is 35/49 vs 39/49 for V21 code/tool, and spot checks showed weaker self-harm/crisis responses in the MoE. The serving path has a deterministic pre-model crisis gate; it is a safety net, not a complete policy. Do not use it for high-stakes legal, medical or financial advice without human review.

## Evaluation

- **610 clean** — internal regression board with 12 dimensions. The primary current ruler is the deterministic `judge_v5` rule score; the older semantic ruler is reported separately. The current internal rule high is **V22 MoE 341/610**; V21 code/tool 339, V21 story 337, the released SFT-10.2 final 334, V5 clean 330 (older semantic 361). These are frozen-ruler point estimates, not a significance claim. **Since 2026-12-28 the primary general score for expert/arithmetic arms is 610-core (470 items = 610 minus the 140 professional-`domain` items, 23% of the board)**; the old 610 is kept as a legacy ruler and the domain set separately as a diagnostic. Under 610-core: V23 6-expert joint fine-tune **259/470**, V22 MoE 258, V21 code/tool 256, V23b B 256, V23b A 255, SFT-10.2 250, V23 reasoning 252, V23 English 248. Composition, `--core-exclude` and the full table are in the [610-core report](docs/bench/board610-core-20261228.md). A **610-v2** board was also built by replacing the 140 domain items with 140 fresh general-capability items (610 items, no domain): base 319, V23b B 317, V23 reasoning 314, V23c 313 ([610-v2 report](docs/bench/board610-v2-20261228.md)).
- **HardBench v1** — 90 deterministic items (arith 30, table 20, inject 12, benign 8, agent 20). V11 37/90, V21 code/tool 33/90, V22 MoE 27/90. V21 code/tool's HardBench-code is 21/30 and tool arith/table are 26/30 and 10/10.
- **Internal 30-item story probe** — greedy surface metrics plus manual reading. V21 story creative averages 268 chars, V22 MoE 182, SFT-10.2 143. These are not a substitute for a frozen LLM judge; no official 0–5 judge was run for V21/V22.
- **Pilot-50** — 5 categories × 10 items (knowledge, reasoning, safety, writing, product); deterministic checks plus rubric. V5 clean 24/50, V11 27/50, V7d 23/50.
- **Ruler noise** — test–retest Cohen's κ = 0.990 (608/610 agreement, ±2 items); item-sampling 95% interval ±19.5 items (±3.2 points). Judge versions are not interchangeable, and scores are only comparable within one frozen ruler.
- **External benchmarks and quick subsets** — CMMLU, GSM8K and other external suites are documented in the [technical report](paper/paper.pdf). They are not the headline here because the current results are not competitive yet; the README keeps the internal 610 board as its primary regression signal.

We report negative results and non-significant gains. The [technical report](paper/paper.pdf) and [SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md) describe the rulers, paired tests, data audits and negative results in detail.

## Usage

### Hugging Face (SFT-10.2 final)

The SFT-10.2 final weights are available as a standard Transformers checkpoint: [`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch). No `trust_remote_code` is needed; the export uses the native `Qwen3ForCausalLM` architecture and matches the source checkpoint (logit cosine 0.999833, max |Δ| 0.2923).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "WILL-GSL/Laniakea-1.5B-from-scratch"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModelForCausalLM.from_pretrained(
    repo_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

prompt = "问：中国的首都是哪里？\n答："
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(
        **inputs, max_new_tokens=64, do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
print(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

Use `问：…\n答：` completion prompts; no chat template is shipped.

### Custom PyTorch checkpoints (other arms)

The other arms are internal checkpoints under `<CKPT_DIR>` on the training host and are not redistributed. V5 clean, V19 SFT-2, V11 HardBench, V7d, V21 code/tool, V21 story and the two V23 MLP-only experts use the custom `.pt` format (`model` state_dict + `meta`) loaded by this repository's runners. The V22 and V23 MoE checkpoints are `Qwen3MoeForCausalLM` safetensors directories with the custom 65k tokenizer; neither is on Hugging Face.

```bash
# repository smoke tests
python -m pytest -q
```

Exact training commands, checkpoint paths and evaluation logs are listed in the [SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md), the [V21 arm report](docs/bench/v21-expert-arms-20261227.md), the [V22 MoE report](docs/bench/moe-v22-phase1-20261227.md), the [V23 expert report](docs/bench/v23-expert-arms-20261227.md), the [V23 6-expert MoE report](docs/bench/moe-v23-6expert-20261227.md) and the [technical report](paper/paper.pdf); checkpoints and logs are not in git and remain on the training host.

## Documentation

- [Technical report — PDF](paper/paper.pdf) · [LaTeX source](paper/paper.tex)
- [Latest SFT-10.1/10.2 audit](docs/audit/sft10-1-sft10-2-20261225.md)
- [V21 specialist arms](docs/bench/v21-expert-arms-20261227.md) · [V21 story samples](docs/bench/v21-story-examples-20261227.md) · [V22 MoE Phase 1](docs/bench/moe-v22-phase1-20261227.md)
- [V23 MLP-only experts](docs/bench/v23-expert-arms-20261227.md) · [V23 6-expert MoE and low-LR joint fine-tune](docs/bench/moe-v23-6expert-20261227.md) · [V23 expert suite](docs/bench/expert_suite_v23.jsonl)
- [V19 knowledge-CPT / SFT notes](docs/sft/sft-v19-cmmlu-20261223.md)
- [V5 clean board](docs/bench/board610_v5clean_20261217.md) · [V11 HardBench](docs/bench/v11-hardbench-20261217.md) · [Pilot-50](docs/bench/smallmodel-pilot-v1/README.md)
- [Model card](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [Deployment notes](docs/deploy/k8s.md)
- [Archived README](docs/_archive-README-20261221.md) (older full run log)

## Repository layout

```text
ops/train/      pre-training and SFT trainers, samplers, data pipelines
ops/eval/       610 / HardBench / CMMLU / code-execution runners
ops/bench/      board builders, judges, tests
ops/serve/      OpenAI-compatible adapter and local chat page
models/         GPT-500 / 1.5B modern decoder, paged attention
research/       pre-training experiments
paper/          paper.tex and compiled PDF
docs/           audits, boards, model cards and runbooks
```

## Licence and acknowledgements

See [LICENSE](LICENSE). Model weights and data artefacts are produced by this repository; third-party evaluation models retain their own licences.

This project is a human–AI collaboration: 夜神月GSK set the direction and evaluation criteria; the DeepSeek Agent handled training, evaluation, data audits and engineering execution. Both sides keep the same rule: verify before training, and check the ruler before believing the score.

## Roadmap / release checklist

- [x] Hugging Face safetensors + `config.json` + tokenizer files (SFT-10.2 final, [WILL-GSL/Laniakea-1.5B-from-scratch](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch))
- [x] Same-base V21 code/tool and V21 story specialist arms trained and evaluated (internal)
- [x] V22 MoE Phase 1: 4-expert top-2 router, 610 / HardBench / story-probe evaluation (internal)
- [ ] GGUF / 4-bit quantization of the released SFT-10.2 export (the November arm already has a q4_k_m test; see the report)
- [ ] public evaluation runner for reproducible 610 / external results
- [ ] red-team and policy document
- [ ] same-`b2` restart control and seed study (open items in the technical report)
- [x] V23 first-pass MLP-only experts from the shared base: reasoning/arithmetic (3,000 steps) and English/translation (2,000 steps), lr 4e-7 — data mix, quality gate and evaluation (underfit: 610 332/330; MLP relative L2 0.14%/0.16%)
- [x] V23 6-expert MoE: random gate N(0,0.02), aux 0.02, top-2, 6,000 router-only steps with per-expert gate/load monitoring; 610 335 (V22 341), no dead experts (internal)
- [x] V23 low-LR joint fine-tune trial: all attention + last 2 layers + routers (0.797B trainable), 1,000 steps; 610 339 (+4, within noise); no HardBench/GSM/arith/suite gain
- [x] V23 vertical-arithmetic lesson arm: reasoning expert + `scratch_vertical` (9,783 rows) with 30% replay, MLP-only lr 2e-6, 1,500 steps; 610 336, arithmetic addition 7/33 (base 0–1/33), overall holdout 21/198; attention frozen (internal)
- [x] V23b reasoning retrain: A (original reasoning mix, lr 2e-6, 1,500 steps) 610 339 / arithmetic holdout 30/198 / GSM 19/300; B (+ expanded vertical bucket, 22% of domain / 15.4% of tokens) 610 340 / 30/198 / GSM 30/300 / suite 26/76; attention frozen (internal)
- [x] V23c LoRA-attention arm from SFT-10.2: MLP + rank-8 LoRA (q/k/v/o), 1,500 steps; arithmetic holdout 40/198, 610-v2 313 (base 319), HardBench 26/90, GSM 27/300, six-probe 43/144 (base 46) (internal)
- [x] V24: raw 233k base full-parameter SFT, 137,239 rows / 20.85M tokens, 5,000 steps; 610-v2 325 (base 319), arith holdout 35/198, HardBench 27/90 (arith 8/30), GSM 34/300, suite 26/76 (internal)
- [x] V25 from-base arithmetic-heavy SFT + creative replay: 610-v2 315, arith 34/198, GSM 38/300, v25 probes 143/360; 11-arm 610-v2 backfill (V21 code/tool 323, V5 clean 320, V21 story 313, ...) (internal)
- [x] V26 from-base MLP+LoRA attention: 610-v2 296, arith 36/198, v26 probes 211/600 — from-base LoRA underperforms full-parameter SFT (internal)
- [x] V27 / V27-2x arithmetic+logic (80% tokens): V27 320/610, arith 36; **V27-2x data doubled + replay 28% → arith holdout 67/198 (33.8%)**, 610-v2 310 (internal)
- [x] V28 English+translation (80%): 610-v2 309, English probe 44/100, agent 33 (internal)
- [x] v26 six-probe baselines (600 items, 100/subject, 14 arms) and three data audits (mixes / SFT / logic) (internal)
- [x] V29 Agent/tool-calling + code expert: 610-v2 318 (agent 43 vs base 48, code 8, reasoning 39), probes_v26 220/600 (codetool 41), 61-item multi-step agent probe 22/61 (base 24); **MLP transplant V29 on SFT-10.2: 610-v2 329 / probes_v26 231**; V27-2x MLP-transplant arith 13/198 (internal)
- [x] V30 6-expert MLP-only MoE: 610-v2 308 (base 319), GSM 20/300, agent 44, reasoning 32; router/co-selection + MLP-transplant screening → MLP-only MoE not viable (internal)
- [x] V31/V32 full-parameter arms (V27-2x recipe): knowledge/facts 313 (knowledge 91/112 new best), format/instruction 316 (fmt 22/35 new best, eq 18/18), Agent+Code v2 319 (code 9/25 new best, codetool probe 42 new best, HardBench 26/90), English/translation 309 (translation 29/37 best-tie, zh↔en 28/31), logic+math v1 306 (failed) / v2 303 (reasoning 37, arith 56/198; logic probe 22, math_extra 20/198); data audit: kb_baike removed, 150,003 rows / 13.25M knowledge mix; top-1 ablation 313 (internal)
- [x] logic/math next shape (ran; both failed): V36 RLVR (SynLogic/Enigmata) → 610 281, probes logic 21 (base 33), logic 300 6/300=2.0%, training stalled at used 0–1/8; V35 algebra/geometry (Chinese Reasoning v1: 10,140 rows = 3,154 unique) → math_extra 18/198 (base 27), Chinese holdout 17/402 unique. Next: filter RL tasks by group-reward variance and start from a stronger logic SFT; for math use verified short-answer data (not long-solution templates), add arithmetic back, or RLVR with a final-answer reward; R1-distill Math/STEM and Math23K/Ape210K still untested
- [x] English arms retrained: V33 translation SFT from real parallel data (TowerBlocks-MT zh↔en + WMT multi-domain 7:3) → WMT23 held-out COMET 0.558→0.716, DPO → 0.734; 610 translation 28→30 via DPO2; V34 separate English patch → 610 english 22→26, probes english 43 (V28 44 still best). Still open: English 28+ (needs better general-English data or translation→English cross-arm distillation)
- [x] MoE/combination next: V37 weight merging works on 1.5B full-param arms — soup_all 337 rule / 230 semantic (new rule best), soup_core 326/226; delta cosines 0.53–0.98 all positive; switching oracle 358 rule / 267 semantic with six experts (needs a router); LoRA-attention experts not first. Next: weight-search soup (include V32/V28/V29-MLP, tune weights), task arithmetic/TIES scan, and a task router for switching
- [ ] V23c/V24 6-expert MoE re-roll after the next expert retrain; V22 4-expert (341) remains the best internal (610 v1) point estimate
- [ ] package V5 clean, V21 code/tool, V21 story, V23 experts, V23 vertical lesson, V11, V7d, V19, V22 MoE, V23 MoE internally
- [ ] per-GPU memory/throughput and fault-domain report for the long pre-training run
