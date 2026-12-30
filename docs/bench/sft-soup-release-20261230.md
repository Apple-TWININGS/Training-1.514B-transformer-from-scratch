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

## From-scratch base and SFT lessons

- **Base:** 45.8B pre-training tokens (41.5B main + 4.3B anneal) on 2 × A800 80GB; custom 65,536-token BPE; 1,513,627,776 parameters; 28 layers, d_model 2304, 16 heads / 4 KV heads, SwiGLU 5120, RoPE, QK-norm, tied embeddings; 4,096 context. Weights start from random initialization.
- **SFT-10.2:** raw 233k base + **307,680 rows / 248,182 unique prompts / 52.4M tokens**; 6,000 packed steps (less than one epoch), batch 2 × 2048, pack + block mask, lr 1e-6, warmup 100, `--no-replacement`, final loss 1.9589. The mix was cleaned for old safety/empathy noise, persona/name contamination, superseded prompts, near-duplicate replay and eval leakage before retraining.
- **Targeted repair vs full retrain:** SFT-10.1 (62,648 rows, 2,357 steps/epoch) produced only local gains and tied the overall board. We kept it as a local/negative result and did the full SFT-10.2 retrain on the cleaned mix.
- **Measurement lesson:** a quick suite can peak at an early checkpoint while the balanced board does not; checkpoint selection used the full per-checkpoint evidence, not a single peak. Small-board differences are not treated as significance claims.
- **Specialist lesson:** narrow SFT arms are not automatically better general models. Merging them with the general SFT checkpoint was the better way to preserve breadth while adding knowledge, format, safety, English and tool behaviour.
- **Partial signals retained, not mislabeled as failures:** a matched IF-data ablation roughly doubled IFEval strict relative to control (not a general win); a GSM/CoT arm moved GSM8K-100 11→15 and reasoning 28→31 while arithmetic dropped; V41 raw-base arithmetic reached 65/198 (base 27) with broader math weak; V41 tool reached 610-v3en 344 and code 9/25 (base 2), BFCL about tied with V32. These are specialist signals with trade-offs. Truly negative/stopped lines remain documented: MLP-only MoE, V35 math, thin raw-base V40 (stopped before training), multitask SFT, and V36 logic RLVR (early reward movement, then zero-variance groups; logic accuracy 2%, general board regressed).

## Why this release

Per the 2026-12-30 direction: release a defensible **general** version rather than a narrow arm that invites criticism on its specialty. A dedicated math arm was not released as "Math" because its broader math diagnostics stayed weak (see the [V41 report](v41-v27style-experts-20261230.md)). The best internal general point estimate was the V38 soup (`v38_soup_v28_replace`), so it was exported and released under a clean name.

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

Public tool-use panel:

| Benchmark | SFT-Soup | SFT-10.2 base |
|---|---:|---:|
| BFCL-100 (fixed subset) | 69/100 = 69.0% | 61/100 = 61.0% |
| BFCL v3 simple (400) | 245/400 = 61.25% | 225/400 = 56.25% |

Other public benchmarks were run as internal diagnostics, but their absolute numbers are low for a 1.5B from-scratch model and are not used as headline evidence for this release. Raw results remain in the source-repository reports for audit; dedicated math/GSM8K and instruction-following work is tracked separately.

Caveats: no significance claims; small fixed panels are efficiency-oriented; 610 and some probes are internal/self-built. Still weak in absolute terms on math, code execution, instruction following and long-form reasoning. Agent rule-board score falls (43 vs 48) despite BFCL gains; do not treat this as a strong autonomous agent. No RLHF or safety red-team on the merged model; one component used DPO.

## Export and verification

- `model.safetensors`: bf16, `Qwen3ForCausalLM` weight layout, 1,513,627,776 params, 3,027,291,072 bytes (~3.03 GB).
- `config.json` uses `model_type: laniakea`; `auto_map` points to the in-repo `configuration_laniakea.LaniakeaConfig` / `modeling_laniakea.LaniakeaForCausalLM` wrapper, so loading requires `trust_remote_code=True`.
- Source-vs-export logit check: cosine **0.999686**, max |Δ| **0.2969** (`export_report.json`).
- Files verified on Hugging Face: `model.safetensors`, `config.json`, `configuration_laniakea.py`, `modeling_laniakea.py`, `tokenizer.json`, `tokenizer_config.json`, `README.md`, `SFT-Soup-report.md`, `inference_example.py`, `requirements.txt`, `technical-report.pdf`, `LICENSE`, `export_report.json`.
- Release commit at export: `a5ef6c56070a361ff305e836a79c7dd595eafd60`; report/card corrections landed in later commits.
- Source checkpoint: `/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt` (internal, not included in the Hub repo).
- Export script: `ops/infer/export_llama_hf.py` (portable repo path; source-vs-export check can run on CPU). The training VM's HF write token was deleted from `/root/_dl/.hf_write_token` after release verification and should be revoked by the account owner.
