# SFT-Soup release (2026-12-30)

Release repository: [`WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)

Internal checkpoint id: `v38_soup_v28_replace`. Public release name: **Laniakea-1.5B-SFT-Soup-from-scratch**.

## What was released

A **linear weight soup**, not a single training run and not a further-training stage. Weights sum to 1.0:

| Component | Weight | Notes |
|---|---:|---|
| SFT-10.2 final | 0.40 | released as `WILL-GSL/Laniakea-1.5B-from-scratch` |
| V31 knowledge | 0.12 | knowledge specialist |
| V31 format | 0.12 | instruction / format / EQ specialist |
| V32 agent+code | 0.12 | agent / tool / code specialist |
| V33-DPO2 | 0.12 | translation + DPO2 (the only DPO component) |
| V28 English | 0.12 | English specialist |
| **Total** | **1.00** | |

The merged model received no additional optimizer steps. The main `Laniakea-1.5B-from-scratch` repository (SFT-10.2 final) was left unchanged. An earlier empty repository created for the internal V38 name was deleted; the public release name does not use a V38 label.

## Why this release

Per the 2026-12-30 direction: release a defensible **general** version rather than a narrow arm that invites criticism on its specialty. V41-Math was not released as "Math": although it reached arithmetic holdout 65/198 (base 27), math_extra was 11/198 (base 27) and GSM8K-100 15/100. The best internal general point estimate was the V38 soup (`v38_soup_v28_replace`), so it was exported and released under a clean name.

## Evaluation

Same-ruler internal comparison (610-v3en replaces 6 legacy Indonesian translation items with 6 English items; board stays 610):

| Arm | 610-v3 | 610-v3en | general140_v25 |
|---|---:|---:|---:|
| SFT-10.2 final | 333/610 | 334/610 | 83/140 |
| V37 soup_all (internal reference) | 350/610 | — | 85/140 |
| **SFT-Soup** | **351/610** | **354/610** | **85/140** |

610-v3en dimensions (soup / base, same item set):

| Dimension | SFT-Soup | base | n |
|---|---:|---:|---:|
| agent | 43 | 48 | 125 |
| code | 4 | 2 | 25 |
| creative | 17 | 13 | 30 |
| english | 32 | 31 | 50 |
| eq | 17 | 16 | 18 |
| fmt | 21 | 20 | 35 |
| halluc | 2 | 2 | 14 |
| knowledge | 88 | 83 | 112 |
| reasoning | 32 | 28 | 82 |
| safety | 56 | 50 | 69 |
| translation | 42 | 41 | 50 |

610-v3 semantic judge (14-arm study): independent strict **252** vs base 219; hybrid-historical **372** vs base 353. Rule and semantic rulers are not interchangeable.

Official public panels:

| Benchmark | SFT-Soup | SFT-10.2 base |
|---|---:|---:|
| CMMLU-150 (fixed subset) | 32/150 = 21.33% | 30/150 = 20.0% |
| IFEval-150 strict (fixed subset) | 17/150 = 11.33% | 9/150 = 6.0% |
| IFEval-150 loose (fixed subset) | 17/150 = 11.33% | 13/150 = 8.67% |
| GSM8K-100 (fixed subset) | 22/100 = 22.0% | 11/100 = 11.0% |
| BFCL-100 (fixed subset) | 69/100 = 69.0% | 61/100 = 61.0% |
| CMMLU-2000 (full) | 462/2000 = 23.1% | — |
| GSM8K full (1,319) | 225/1319 = 17.06% | — |
| BFCL v3 simple (400) | 245/400 = 61.25% | 225/400 = 56.25% |

IFEval instruction-level: strict 35/229 = 15.28%, loose 36/229 = 15.72%.

Caveats: no significance claims; small fixed panels are efficiency-oriented; 610 and some probes are internal/self-built. Still weak in absolute terms: CMMLU 23.1%, GSM8K full 17.06%, IFEval strict 11.33%. Agent rule-board score falls (43 vs 48) despite BFCL gains; do not treat this as a strong autonomous agent. No RLHF or safety red-team on the merged model; one component used DPO.

## Export and verification

- `model.safetensors`: bf16, native `Qwen3ForCausalLM` layout, 1,513,627,776 params, 3,027,291,072 bytes (~3.03 GB).
- Source-vs-export logit check: cosine **0.999686**, max |Δ| **0.2969** (`export_report.json`).
- Files verified on Hugging Face: `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `README.md`, `SFT-Soup-report.md`, `inference_example.py`, `requirements.txt`, `technical-report.pdf`, `LICENSE`, `export_report.json`.
- Release commit at export: `a5ef6c56070a361ff305e836a79c7dd595eafd60`; report/card corrections landed in `225e82f` and `c958510`.
- Source checkpoint: `/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt` (internal, not included in the Hub repo).
- Export script: `ops/infer/export_llama_hf.py` (portable repo path; source-vs-export check can run on CPU). The training VM's HF write token was deleted from `/root/_dl/.hf_write_token` after release verification and should be revoked by the account owner.
