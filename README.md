# Laniakea-1.5B

**A 1.51B-parameter decoder-only language model trained from scratch on 2 × A800 (45.8B tokens), Chinese-first, with a custom 65k tokenizer and an audited evaluation ruler.**

![Params](https://img.shields.io/badge/Params-1.51B-blue)
![Tokens](https://img.shields.io/badge/Pretraining-45.8B_tokens-blue)
![Context](https://img.shields.io/badge/Context-4096-9cf)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research_Preview-orange)

[Hugging Face weights](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [SFT-Soup release](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch) · [中文 README](README.zh.md) · [Technical report (PDF)](paper/paper.pdf) · [Latest SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md) · [Model card](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)

Laniakea-1.5B is a research project about how far a small, fully self-trained language model can go: a custom tokenizer, a 45.8B-token pre-training run, audited data, and an evaluation stack whose ruler is checked before its scores are trusted. It is not a wrapper around Qwen, Llama, or another base model; the weights start from random initialization.

> **Status:** research preview. Two checkpoints are released on Hugging Face. **SFT-10.2 final** is the main baseline at [`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch); **[SFT-Soup](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)** is an additional general model that merges SFT-10.2 final (0.40) with five specialists (0.12 each). Weights use the `Qwen3ForCausalLM` layout but the repos use a custom `model_type: laniakea` wrapper, so `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` is required. Other arms remain custom PyTorch checkpoints on the training host.

Most internal research arms (V21–V46: MLP-only experts, LoRA-attention arms, full-parameter SFT specialists, the V37/V38 weight-merging work, V41/V44a specialists and V45/V46 MoE) live on the training host and are not redistributed, with one exception: the weight-merged `v38_soup_v28_replace` is released as **SFT-Soup**. The full chronological experiment log has moved to the [internal arms log](docs/bench/internal-arms-log.md); current results are in the [610-v3 / general140_v25 report](docs/bench/general140-balanced-v25-20261229.md), the [V37 report](docs/bench/v37-expert-combination-20261229.md) and the [SFT-Soup release report](docs/bench/sft-soup-release-20261230.md).

## At a glance

| | |
|---|---|
| **Parameters** | 1,513,627,776 |
| **Architecture** | Decoder-only Transformer: `d_model=2304`, 28 layers, 16 attention heads, 4 KV heads (GQA), SwiGLU 5120, RoPE, QK-norm, RMSNorm, tied embeddings |
| **Context** | 4,096 tokens |
| **Tokenizer** | custom BPE, 65,536 tokens |
| **Pre-training** | 45.8B tokens (233,078 steps × 196,608: 33.33B before the December continuation + 12.5B continuation with a fixed6 anneal tail) on 2 × A800 80GB; ~21.6k tokens/s; raw 233k-step base |
| **Knowledge CPT** | V19: +2.5B tokens from raw 233k (step 245,716) |
| **Released SFT baseline** | SFT-10.2 final: raw 233k base + 307,680 rows, 6,000 packed steps |
| **Additional released general model** | **SFT-Soup-from-scratch**: 0.40 × SFT-10.2 final + 0.12 × five specialists (V31 knowledge, V31 format, V32 agent+code, V33-DPO2, V28 English); **610-v3 351**, **610-v3en 354**, general140_v25 85/140 |
| **Current best general point estimate** | **610-v3** (balanced general140_v25): **V38 soup_v28_replace 351 / 610** (V37 soup_all 350; base 333; both soups 85/140 on general140_v25), released publicly as **SFT-Soup-from-scratch**; 610-v3en **354** vs base 334. A 14-arm 610-v3 semantic re-judge keeps v28_replace top under strict and hybrid rulers; the +1 rule item over soup_all is directional only. V21–V46 v3/v3en results and retention notes are in **Internal arms at a glance** below. |
| **Languages** | Chinese-first with English; some multilingual material appears in evaluation and SFT data |
| **Release** | SFT-10.2 final on [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) and SFT-Soup on [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch) (both `model.safetensors` + custom `model_type: laniakea` config/tokenizer; loading requires `trust_remote_code=True`, MIT) |

## Model family: which checkpoint for what?

| Arm | Best suited for | Headline result |
|---|---|---|
| **SFT-10.2 final** | Main released general baseline | **610-v3 333 / 610** (v1 rule 334; v1 hybrid-semantic 367) |
| **SFT-Soup** (released as `Laniakea-1.5B-SFT-Soup-from-scratch`; internal id V38 soup_v28_replace) | Additional released general model; current best 610 point estimate (semantic strict/hybrid top; +1 over soup_all not robust) | **610-v3 351**; 610-v3en 354; general140_v25 85/140; v1 hybrid-semantic 380 |
| **V37 soup_all** (internal) | Prior best; v3 reference | **610-v3 350**; semantic 369 (hybrid) / 245 (strict) on v3 |
| **V5 clean** | Older short-answer / compliance reference | 610-v1 330; older semantic 361 |
| **V21–V46** (internal) | Historical and current research arms | see the consolidated table below |

**SFT-10.2 final** and **SFT-Soup** are packaged on Hugging Face. Everything else is an internal research result; not all historical checkpoints are retained (see the retention note below). Scores on different board versions and rulers are not comparable; the current primary board is 610-v3, while 610-v1 is kept for history; the harder 610-v2 stress board is archived but its scores are not published in this README.

## Internal arms at a glance (V21–V46, selected)

**610-v2 scores are withheld.** 610-v2 is the hard `general140_v24` stress board; it is not the primary disclosed board, and its scores are not published in this README. The table below reports 610-v3/610-v3en results and non-610 specialist metrics only. **Weights are not all retained**: several historical arm checkpoints have been deleted from the training host (including the V30/V45/V46 MoE directories and earlier MLP-only arms); this is a results archive, not a download index. The only released weights are SFT-10.2 final and SFT-Soup (`V38 soup_v28_replace`). Full historical details: [internal arms log](docs/bench/internal-arms-log.md) (the V21–V39 archive) and the linked reports for V41/V44a/V45/V46.

| Arm | Key result |
|---|---|
| V21 code/tool | 610-v1 **339**; HardBench 33/90; code 21/30 |
| V21 story | 610-v1 **337**; creative 14/30; 30-probe average 268 chars |
| V22 MoE | 610-v1 **341**; HardBench 27/90; not expert superposition |
| V23 MLP-only / LoRA-attention / 6-expert MoE | no general gain |
| V24 / V25 / V26 / V27 / V27-2x | V27-2x arithmetic 67/198 |
| V28 English | English probe 44/100; agent 33 |
| V29 Agent+code | agent 43 (base 48), code 8; probes_v26 220/600 |
| V29 MLP transplant (diagnostic) | probes_v26 231/600 |
| V30 MLP-only MoE | negative result |
| V31 knowledge / format / English / logic+math | knowledge 91/112, fmt 22/35 |
| V32 Agent+Code | **610-v3 337**; code 9/25; probes_v26 220 |
| V33 SFT / DPO / DPO2 | translation 28→30/37; WMT23 held-out COMET 0.734 |
| V34 English patch | English 26; probes english 43 |
| V35 algebra/geometry | math_extra 18/198 (base 27); 3,154 unique rows → failed |
| V36 logic RLVR | logic probe 21 (base 33); 300-item 2.0% = base → failed |
| V37 soup_all / soup_core / ties5 | **610-v3 350 / 339 / 337** |
| V38 soup search | V28-add 344; V28+DPO 342; high-V32+V28 **350** (ties soup_all, general140 84); knowfmt 345; TIES6 **general140 92**, total 340 |
| V38 soup_v28_replace | **610-v3 351** (general140_v25 85); V28 replaces V34 at the same 0.12 weight; +1 over soup_all → directional only; semantic 610-v3 strict 252 / hybrid-hist 372 (both top); ties6 leads independent hist 274 |
| V38_multitask SFT | **610-v3 313** (general140_v25 77/140); below base 333 → negative result |
| V39 full-parameter experts (mt_en / math_cot / tool_code) | v3 317 / 324 / 335; **no arm beat its best initialization**: mt_en WMT COMET 0.7192 vs V33-DPO2 0.7385; math_cot GSM 15/100 but arith 14/198, math_extra 19/198; tool_code BFCL **66.25%** = V32, 610 335 < V32 337 → negative/neutral |
| V41 V27-2x-style raw-base experts (math / tool / mt_en_clean) | v3en: math 335, arith 65/198 but math_extra 11/198; tool 344, BFCL 65.5%; mt_en 327, translation 46/50 rule-only (strict semantic 36/50) but WMT23 COMET **0.6771** < V33-DPO2 0.7385 → translation negative |
| V45 SoupMoE (new 6-expert MoE from SFT-Soup ingredients) | v3en: 610 **339** (base 334, SFT-Soup 354); **+5 over base = successful MoE by the project bar**; better than V30, 15 below the stronger soup reference |
| V46 Soup-anchor MoE (SFT-Soup always-on anchor + top-1 residual to five specialists) | v3en: 610 **342** (base 334, V45 339, SFT-Soup 354); **+8 over base = best MoE**; routed residual is a net cost of 12 vs the anchor |
| V44a story (raw base, V27-2x scale, 3750 steps) | v3en: 610 319 (general specialist trade-off); **short creative prompts up**: creative30 LLM judge **1.533** vs base 1.133 / SFT-Soup 1.300; v7probe 18 **1.667** vs base 1.444; but **10 full titled stories still weak** (judge overall 1.1/5, SFT-title 1.0 vs new-title 1.2; one original greedy empty) → relative gain, not a mature story writer |
| MoE / full-parameter routing (offline) | v3: dim oracle 371, per-question 449; rule router 342; CV dim-router 346; nested-CV confidence-gated mean **351.8** (341–360) vs single best soup 351 → not deployed |

`probes_v26` is a 600-item internal directional probe suite (100 each: arithmetic, logic, English, codetool, story, safety; rule-scored, total /600). It is **not** a 610 board and not a public benchmark; like HardBench, arith holdout and expert_suite_v23, it is an internal diagnostic.

- **External references (official, fixed small subsets):** GSM8K-100 / BFCL-100 are in `docs/bench/external_small/`; see the [GSM8K/BFCL report](docs/bench/external-gsm8k-bfcl-20261229.md). Panel: GSM8K-100 base 11% / soup_all 21% / high-V32+V28 21% / v28_replace 22%; BFCL-100 61% / 69% / 70% / 69%.
- **Four rulers (summary).** Rule v5/v6; hybrid-historical semantic; independent historical-rubric; independent strict 0/1. The primary 610-v3 semantic results are in the next bullet; 610-v2 hard-stress scores are not disclosed in this README.
- **Balanced general140_v25:** reasoning 35 (arithmetic 9, applied 9, logic 9, code 8), knowledge 25, fmt 20, safety 20, English 20, translation 20; base 83/140, ties5 90, V28 87, soup_all 85. Details: [610-v3 / general140_v25 report](docs/bench/general140-balanced-v25-20261229.md).
- **610-v3 semantic judge (14 arms):** independent strict v28_replace 252 (base 219; V32 248, knowfmt 247, soup_all 245); independent historical ties6_v28 274, v28_replace 271, base 243; hybrid-historical (old-leaderboard-comparable) v28_replace 372, soup_all 369, knowfmt 367, high-V32+V28 366, base 353. The +1 over soup_all is not a robust margin; no significance claim. Details: [610-v3 semantic report](docs/bench/semantic-judge-610v3-20261229.md).
- **Negative results retained:** MLP-only expert/MoE line, V35 math, V36 logic RLVR, V38_multitask SFT, V39 full-parameter expert retries (mt_en/math_cot/tool_code; see [V39 report](docs/bench/v39-fullparam-experts-20261230.md)), offline full-parameter expert switching. Do not treat these as general gains. See the [MoE/routing report](docs/bench/moe-routing-20261229.md).

## SFT-10 lineage results

**Read the board and ruler first.** This table is the **historical 610-v1 rule board (`judge_v5`)** only; it is not the 610-v3/v3en primary board or the semantic board used elsewhere in this README. The same SFT-10.2 final checkpoint scores **334 on 610-v1 rule**, **333 on 610-v3 rule**, and **334 on 610-v3en rule**. SFT-10 and SFT-10.1 were evaluated only on 610-v1 rule, so they have no 610-v3/v3en or semantic equivalent here.

| Model | V arm | 610-v1 (`judge_v5`, rule) |
|---|---:|---:|
| V5 clean | **V5** | 330 |
| SFT-10 final | — (SFT-10 lineage) | 327 |
| SFT-10.1 best (step 1200) | — | 331 |
| SFT-10.2 step 1000 | — | 326 |
| **SFT-10.2 final (step 6000)** | **— (not a V arm)** | **334** |

**Semantic board (different ruler, 610-v1).** On the **610-v1 hybrid-semantic** board (rule passes kept; only rule failures re-judged), **SFT-10.2 final = 367/610** (scope A 337; independent strict 0/1 235; rule 334) and **SFT-Soup** (`V38 soup_v28_replace`, 0.40 × SFT-10.2 final + five experts at 0.12 each) = **380/610** (scope A 355; independent strict 0/1 260; 610-v1 rule 350). **380 belongs to SFT-Soup, not SFT-10.2. Neither 367 nor 380 is a `judge_v5` rule score, and neither is directly comparable to the 610-v3/v3en rule numbers elsewhere.** The 367/380 headline in the technical report refers to these two values.

| 610-v1 | SFT-10.2 final | SFT-Soup (V38 soup_v28_replace) |
|---|---:|---:|
| rule (`judge_v5`) | 334 | 350 |
| hybrid-semantic | 367 (scope A 337) | 380 (scope A 355) |
| independent strict 0/1 | 235 | 260 |

**V numbers.** SFT-10 / SFT-10.1 / SFT-10.2 are rebuilds within the **SFT-10 lineage**, not V-numbered arms; **SFT-10.2 final has no V number**. **V5 clean is V5**; V10, V11 and others are earlier separate SFT experiments; **V21 story and several later experts initialize from SFT-10.2 final**, which does not make SFT-10.2 "V21". Current V arms: [internal arms log](docs/bench/internal-arms-log.md).

SFT-10.2 final was the top point estimate within the SFT-10 lineage: **+4 items over V5 clean**. The paired difference is 54 SFT-only versus 50 V5-only wins, exact McNemar **p = 0.769** — a new best point estimate at the time, not a statistically decisive or all-dimension win.

Against V5 clean, SFT-10.2 final gains most on **agent (+7)**, **reasoning (+3)** and **translation (+2)**, and loses most on **creative (−5)**, **code (−2)**, **safety (−2)** and **knowledge (−2)**. The two models are therefore useful for different things:

- **SFT-10.2 final** — the released general baseline and the SFT-10 lineage candidate for agentic, reasoning-heavy and translation tasks.
- **V5 clean** — the better short-answer/compliance and creative baseline; it still wins the creative dimension (18/30 vs 13/30) and keeps the old semantic score.

Quick benchmark subsets are deliberately not repeated here; these SFT-10 results and caveats are in the [technical report](paper/paper.pdf) and [SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md).

## Training

### Pre-training and knowledge CPT

- **Pre-training:** 45.8B tokens on 2 × A800 80GB (the 33.33B step-169,500 snapshot plus a 12.5B December continuation: v8h–v8i17 and a fixed6 anneal tail), roughly 21.6k tokens/s, ending at the raw 233k-step base.
- **V19 knowledge CPT:** +2.5B tokens from the raw 233k base (step 245,716): 1.664B new tokens (reasoning 698.8M, English 467.8M, filtered Chinese encyclopedia 497.4M) plus 0.836B clean old core. Every profile stays below one pass.
- **V19 SFT-2:** two-stage SFT (201,257 general rows, then 12,977 official-format MCQ rows) is the knowledge-oriented SFT baseline.
- **CPT v3 1.5B pilot (2027-01-01):** final snapshot step 238,087 (46.81B tokens); 610-v3 **313/610** (raw base 313) and 610-v3en **315/610** (raw base 317). Reasoning +5 and fmt +3, safety −3 and English −3, knowledge flat; no V19-style collapse. The SFT-10.2 recipe retrained on it reaches **339/610** on 610-v3en (+5 vs raw-base 334; strict 226 / historical 253), one item short of the 340 gate; V21 code/tool, V42b-GSM and SFT-Soup on the CPT base are pending. Base-level pilot, not a released model. Details: [CPT v3 report](docs/bench/cpt-v3-1p5b-20270101/README.md).

### SFT-10.2 final

- **Data:** 307,680 rows / 248,182 unique prompts / 52.38M tokens. Mixture: cleaned SFT-10 base 223,530 rows (already includes one copy of `e_creative`, 10,194 rows) + the previously omitted E safety/EQ set 24,652 rows ×3 + one further `e_creative` copy (10,194 rows) = 307,680. Old low-quality safety/empathy buckets and name/persona-tagged rows were removed; two known near-paraphrase replay prompts were dropped.
- **Optimisation:** raw 233k init; 6,000 packed steps, batch 2 × 2048, lr 1e-6, 100-step warmup, block-diagonal attention mask, no replacement; final loss 1.9589.
- **No bad-answer SFT, correction-pair SFT or DPO** was used.
- **Checkpoint:** `<CKPT_DIR>/ckpt_sft_v102_full.pt`
- **Training data:** `<CKPT_DIR>/sft_v20/sft10_2_full_mix_v1.jsonl`

SFT-10.1 was a targeted repair from SFT-10 step 8000 (62,648 rows, 2,357 steps, lr 3e-7). It reached 610 = 331 at step 1200 but did not recover the broader evaluation profile, so it was not adopted. Details are in the [SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md).

Internal arm training details (V21–V39 archive) are in the [internal arms log](docs/bench/internal-arms-log.md); V41/V44a/V45/V46 are in the linked reports.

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

- **Tokens:** 45.8B (233,078 × 196,608: 33.33B before the December continuation plus 12.5B continuation; the last ≈4.9B tokens use the fixed6 anneal). The 20×N rule of thumb is ≈30.3B for 1.51B parameters, so this is ≈1.5× over-trained — a deliberate small-model trade-off for cheaper inference.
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
- Negative results are kept in the [internal arms log](docs/bench/internal-arms-log.md): SFT-10.1 reached 331/610 at step 1200 but was not adopted; the MLP-only expert/MoE line, V35 math and V36 logic RLVR did not produce general gains.
- Fault-domain and NCCL incident history is in the archived run log, not summarized here.

### Deduplication and PII

- **MinHash / near-duplicate:** the corpus tooling uses document-level MinHash over token 5-grams (32 permutations, 16 bands × 2 rows) plus LSH and union-find, writing per-profile `dedup_keep.npy`; the archived v21 ledger records 35/35 profiles processed, with large drops in code and law profiles. Several SFT builders and audits also use MinHash/LSH for near-duplicate prompts and answers. Coverage is not universal: some sources use exact hashes only (e.g. OpenMathReasoning problem dedup), and residual near-duplicate risk is audited per dataset.
- **PII / secrets:** document-level cleaning drops texts containing phone numbers, 18-digit IDs, emails, or QQ/WeChat contact details; the agent-log builder regex-redacts HF/API/GH/AWS/GCP/Slack tokens, private keys, passwords, phone, ID card and email; the RAG builder uses the same name/amount redaction rules. Audits removed the CWT/law source from V19 CPT because sampled court documents contained personal data. These are regex/rule-based filters, not a full NER model: recall is not guaranteed, and audits still flag residual informal PII in some web/legal text. See [dedup tool](ops/corpus/_dedup_profile_gpu.py), [PII cleaner](ops/corpus/_clean_bins.py), [agent-log redactor](ops/corpus/_build_dsh_agent_logs.py) and the v21 ledger.

## Strengths and limits

**Good at**

- **A reproducible 1.5B baseline.** SFT-10.2 final is released on Hugging Face; 610-v3 333. The project includes data audits, ruler checks and archived negative results.
- **Combining specialists.** V37 soup_all (**610-v3 350**) merges the knowledge, format, Agent+Code, translation and English experts. A follow-up weight soup that replaces V34 with V28 at the same 0.12 weight (**V38 soup_v28_replace**) scores **351/610** on 610-v3 rule with 85/140 on general140_v25 — one item above soup_all, the current best point estimate; the difference is directional, and the 14-arm 610-v3 semantic re-judge keeps v28_replace top under strict and hybrid rulers but finds no robust margin over soup_all.
- **Narrow specialist gains.** V31 knowledge 91/112, V31 format 22/35, V32 code 9/25, V33 translation 30/37 with WMT23 held-out COMET 0.734 vs base 0.558, and V28 English probe 44/100 are real slice improvements, not general wins.
- **Evaluation discipline.** The project reports rule, hybrid-historical, independent historical-rubric and independent strict 0/1 rulers; 610-v1/v2/v3 are separated; negative results are retained.

**Not good at yet**

- **Reasoning and arithmetic.** On balanced general140_v25, base is only 83/140: reasoning 11/35 (arithmetic 3/9, applied 1/9, logic 5/9, code reading 2/8), format 11/20. V35 (algebra/geometry) failed on template-duplicated data and V36 logic RLVR stalled at zero variance. Do not treat any 1.5B arm here as a strong reasoning model.
- **Format / instruction following.** fmt is 11/20 in general140_v25; the V31 format arm improves only to 13/20.
- **Trade-offs between specialists.** soup_all loses agent (42 vs base 48) and some English versus base; V28 is strong on general140_v25 (87) but only 322 on 610-v3. No single arm dominates every dimension.
- **Switching between full-parameter experts.** Offline on 610-v3 the per-dimension oracle is 371 and the per-question oracle 449 versus 351 for the best soup, but a TF-IDF task router (95.6% dimension accuracy) scores 346, and nested-CV confidence-gated routing averages 351.8 (341–360) — no stable gain over the single merged model. Not implemented; a deployable router would need much larger per-dimension gaps. Details: [MoE/routing report](docs/bench/moe-routing-20261229.md).
- **Long-form story, code execution and product safety.** These remain weak; there has been no red-team. The research preview is not a safety-reviewed release; the serving path's deterministic crisis gate is a safety net, not a complete policy.
- **Statistical strength.** The 610 board has a ±19.5-item sampling interval; 140-item subscores (±3–5 items) are directional only. No new significance claim is made, and scores from different board versions or rulers are not interchangeable.

## Evaluation

- **610-v3 (primary, 2026-12-29).** 610-core 470 + balanced general140_v25 140, scored by deterministic `judge_v5` (rule). Base SFT-10.2 333; V37 soup_all 350; V38 soup_v28_replace 351 (general140_v25 85). A 14-arm semantic re-judge on v3 gives independent strict 252 for v28_replace (base 219) and hybrid-historical 372 (base 353); independent historical is led by ties6_v28 at 274 (v28_replace 271). The harder 610-v2 general140_v24 stress board is archived; its scores are not disclosed in this README. 610-v1 is the old leaderboard board (base 334). These versions are not comparable.
- **610-v1 semantic board.** On the 610-v1 hybrid-semantic board (rule passes kept; only rule failures re-judged), SFT-10.2 final scores **367/610** (scope A 337; independent strict 0/1 235; rule 334) and SFT-Soup scores **380/610** (scope A 355; independent strict 0/1 260; 610-v1 rule 350). 380 belongs to SFT-Soup, not SFT-10.2; these semantic numbers are a different ruler from the `judge_v5` rule column in the SFT-10 lineage table.
- **Four rulers.** Rule v5/v6; hybrid-historical semantic (old leaderboard protocol); independent historical-rubric rejudge; independent strict 0/1. Judge versions are not interchangeable. On 610-v3 (14 arms) the corresponding hybrid-historical / independent-strict numbers are base 353 / 219 and v28_replace 372 / 252. The 610-v2 hard-stress scores are not disclosed in this README.
- **Specialist suites.** probes_v26 (600), the expert suite (76), WMT23 held-out + COMET-22, math_extra, the 300-item logic check and HardBench remain the diagnostics for task-specific claims. Translation is judged by COMET/WMT23, not by the 610 keyword dim alone.
- **Noise.** Test–retest κ = 0.990 (608/610 agreement), item-sampling 95% interval ±19.5 items; 140-item subset gaps of ±3–5 items are directional. No new significance claim is made.
## Usage

### Hugging Face (SFT-10.2 final)

The SFT-10.2 final weights are available as a Transformers checkpoint: [`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch). The weights use the `Qwen3ForCausalLM` layout, wrapped by an in-repo `LaniakeaConfig`/`LaniakeaForCausalLM` (`model_type: laniakea`); pass `trust_remote_code=True`. Exported logits match the source checkpoint (logit cosine 0.999833, max |Δ| 0.2923).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "WILL-GSL/Laniakea-1.5B-from-scratch"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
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

### Hugging Face (SFT-Soup-from-scratch)

The additional general release is [`WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch): a linear weight merge of SFT-10.2 final (0.40) with five specialists (0.12 each), with **no further training**. It reaches **610-v3en 354/610** vs base 334 and **BFCL-400 61.25%** vs 56.25%; load it with the same code above by changing `repo_id`. It is a general completion model, not a chat-tuned assistant, and its agent rule-board score is lower than base (43 vs 48) despite BFCL gains. See the [SFT-Soup release report](docs/bench/sft-soup-release-20261230.md) and the [Hub model card](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch) for the from-scratch/SFT notes, evaluation details and caveats.

### Custom PyTorch checkpoints (other arms)

Other arms are internal checkpoints under `<CKPT_DIR>` on the training host and are not redistributed. The V37 soups and V31–V34 specialists use the custom `.pt` format (`model` state_dict + `meta`) loaded by this repository's runners; the archived V22/V23 MoE experiments used separate safetensors directories. See the [V37 report](docs/bench/v37-expert-combination-20261229.md) and the [internal arms log](docs/bench/internal-arms-log.md).

```bash
# repository smoke tests
python -m pytest -q
```

Training commands, checkpoint paths and evaluation logs for the historical internal arms are in the [internal arms log](docs/bench/internal-arms-log.md) and the [SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md); current work is in the [610-v3/general140_v25 report](docs/bench/general140-balanced-v25-20261229.md) and the [V37 report](docs/bench/v37-expert-combination-20261229.md). Checkpoints and logs remain on the training host.

## Documentation

- [Technical report — PDF](paper/paper.pdf) · [LaTeX source](paper/paper.tex)
- [610-v3 / general140_v25 report](docs/bench/general140-balanced-v25-20261229.md) · [V37 expert combination](docs/bench/v37-expert-combination-20261229.md) · [Four rulers](docs/bench/ruler-decomposition-20261229.md) · [Semantic judge](docs/bench/semantic-judge-20261229.md)
- [V35/V36 math/logic](docs/bench/v35-v36-math-logic-20261229.md) · [V33/V34 English](docs/bench/v33-v34-english-20261229.md) · [judge_v6 audit](docs/bench/judge-v6-audit-20261229.md)
- [Internal arms log (V21–V39 archive)](docs/bench/internal-arms-log.md) · [SFT-10.1/10.2 audit](docs/audit/sft10-1-sft10-2-20261225.md)
- [V5 clean board](docs/bench/board610_v5clean_20261217.md) · [Pilot-50](docs/bench/smallmodel-pilot-v1/README.md)
- [SFT-Soup release report](docs/bench/sft-soup-release-20261230.md) · [V41 expert report](docs/bench/v41-v27style-experts-20261230.md) · [judge audit](docs/bench/judge-audit-20261230.md)
- [6-model 610 small board (v3en, work in progress)](docs/bench/small-board-610v3en-20261230.md) · [V42-GSM report](docs/bench/v42-gsm-specialist-20261230.md)
- [V43 six-expert fusion (IF6 negative result)](docs/bench/v43-fusion-six-20261230.md)
- [10-arm semantic / language-feel / fact-error review (v3en)](docs/bench/semantic-language-fact-610v3en-20261230.md)
- [Model card (SFT-10.2 final)](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [Model card (SFT-Soup)](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch) · [Deployment notes](docs/deploy/k8s.md)

## Repository layout

```text
ops/train/      pre-training and SFT trainers, samplers, data pipelines
ops/eval/       610 / HardBench / code-execution runners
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

- [x] Hugging Face release of SFT-10.2 final.
- [x] Additional Hugging Face release of **SFT-Soup-from-scratch** (`v38_soup_v28_replace`, best general point estimate; [release report](docs/bench/sft-soup-release-20261230.md)).
- [x] Internal expert programme V21–V46 and the balanced 610-v3 evaluation.
- [x] V38 weight-search soups (best: soup_v28_replace 351) and an offline full-parameter routing baseline (did not beat the best soup; no MoE switching deployed).
- [ ] V38 SFT arms: format/instruction and a balanced-general refresh (see the internal queue).
- [ ] V35 math data rebuild (unique, verified questions) and V36 logic RLVR retry only after data/variance audits.
- [ ] GGUF / 4-bit quantization; public evaluation runner; red-team and policy document; per-GPU memory/throughput report.
- [ ] Package internal checkpoints (not on Hugging Face).
