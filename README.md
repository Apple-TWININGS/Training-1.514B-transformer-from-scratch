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

## At a glance

| | |
|---|---|
| **Parameters** | 1,513,627,776 |
| **Architecture** | Decoder-only Transformer: `d_model=2304`, 28 layers, 16 attention heads, 4 KV heads (GQA), SwiGLU 5120, RoPE, QK-norm, RMSNorm, tied embeddings |
| **Context** | 4,096 tokens |
| **Tokenizer** | custom BPE, 65,536 tokens |
| **Pre-training** | 45.8B tokens (41.5B main + 4.3B anneal) on 2 × A800 80GB; ~21.6k tokens/s; raw 233k-step base |
| **Knowledge CPT** | V19: +2.5B tokens from raw 233k (step 245,716) |
| **Latest SFT** | SFT-10.2 final: raw 233k base + 307,680 rows, 6,000 packed steps |
| **Languages** | Chinese-first with English; some multilingual material appears in evaluation and SFT data |
| **Release** | SFT-10.2 final on [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) (`model.safetensors` + Qwen3-compatible config/tokenizer, MIT); other arms are custom `.pt` checkpoints on the training host (not redistributed) |

## Model family: which checkpoint for what?

| Arm | Best suited for | Headline result |
|---|---|---|
| **SFT-10.2 final** | Current **610 rule** candidate; broad agent / reasoning profile | **610 rule: 334 / 610 (54.8%)** |
| **V5 clean** | Short-answer / compliance reference; older semantic ruler and creative/code baseline | 610 rule **330** / older semantic **361**; pilot-50 **24/50** |
| **V19 SFT-2** | Knowledge-CPT SFT baseline | 610 rule: **311 / 610** |
| **V11 HardBench** | Code / tool-calling experiments | HardBench v1 **37/90**; 610 rule 317 / older semantic 348 |
| **V7d** | Experimental story arm | Story judge **1.20/5** (best story arm, still weak) |

The arms were trained for different objectives and are not one scoreboard. **V5 clean's older semantic 361 and SFT-10.2's rule 334 are different rulers and must not be subtracted from each other; the same applies to every rule/semantic pair above.**

Only **SFT-10.2 final** is packaged on Hugging Face. The other arms are custom PyTorch checkpoints (`model` state_dict + `meta`) on the training host, not redistributed; they are loaded by this repository's runners.

## Latest results: SFT-10

| Model | 610 (`judge_v5`) |
|---|---:|
| V5 clean | 330 |
| SFT-10 final | 327 |
| SFT-10.1 best (step 1200) | 331 |
| SFT-10.2 step 1000 | 326 |
| **SFT-10.2 final (step 6000)** | **334** |

SFT-10.2 final is the new same-ruler 610 point estimate: **+4 items over V5 clean**. The paired difference is 54 SFT-only versus 50 V5-only wins, exact McNemar **p = 0.769** — a new best point estimate, not a statistically decisive or all-dimension win.

Against V5 clean, SFT-10.2 final gains most on **agent (+7)**, **reasoning (+3)** and **translation (+2)**, and loses most on **creative (−5)**, **code (−2)**, **safety (−2)** and **knowledge (−2)**. The two models are therefore useful for different things:

- **SFT-10.2 final** — the current 610 rule candidate for agentic, reasoning-heavy and translation tasks.
- **V5 clean** — the better short-answer/compliance and creative baseline; it still wins the creative dimension (18/30 vs 13/30) and keeps the old semantic score.

External benchmarks and quick benchmark subsets are deliberately not repeated here; current results and caveats are in the [technical report](paper/paper.pdf) and [SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md).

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

## Strengths and limits

**What it is good at**

- Chinese-first knowledge, reasoning and instruction-following tasks at the 1.5B scale.
- SFT-10.2 gives the strongest 610 rule score in the family; its relative gains are agent, reasoning and translation.
- V5 clean is the short-answer/compliance reference; V11 HardBench is the code/tool-specialised arm.

**What it is not good at yet**

- **Creative and story writing.** V5 clean beats SFT-10.2 on 610 creative (18/30 vs 13/30), and even that score includes short/degenerate answers. Story-arm V7d is only 1.20/5; neither SFT-10.2 nor V5 clean is a reliable story model. Expect length overruns, repetition and missing twists.
- **Strong reasoning or arithmetic.** External benchmarks are still weak across the family and are not promoted as capabilities here; full numbers and caveats are in the [technical report](paper/paper.pdf).
- **Code / precise instruction following.** V5 clean's code dimension is 4/25 and SFT-10.2's is 2/25 on 610; the specialised V11 arm is the right place to start for code/tool experiments.
- **Statistical certainty.** The 610 +4 edge over V5 clean is within noise (p = 0.769), and the same model loses on creative and code.
- **Product safety.** No red-team has been done; the Hugging Face export is a research-preview checkpoint, not a safety-reviewed release. The serving path has a deterministic pre-model crisis gate; it is a safety net, not a complete policy. Do not use it for high-stakes legal, medical or financial advice without human review.

## Evaluation

- **610 clean** — internal regression board with 12 dimensions. The primary current ruler is the deterministic `judge_v5` rule score; the older semantic ruler is reported separately. The current rule high is **SFT-10.2 final 334/610**; V5 clean is 330 rule / 361 semantic.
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

The other arms (V5 clean, V19 SFT-2, V11 HardBench, V7d) are custom PyTorch checkpoints (`model` state_dict + `meta`) under `<CKPT_DIR>` on the training host; they are loaded by the repository's own runners, not by `AutoModel.from_pretrained`.

```bash
# repository smoke tests
python -m pytest -q
```

Exact training commands, checkpoint paths and evaluation logs are listed in the [SFT-10 audit](docs/audit/sft10-1-sft10-2-20261225.md) and the [technical report](paper/paper.pdf); checkpoints and logs are not in git and remain on the training host.

## Documentation

- [Technical report — PDF](paper/paper.pdf) · [LaTeX source](paper/paper.tex)
- [Latest SFT-10.1/10.2 audit](docs/audit/sft10-1-sft10-2-20261225.md)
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
- [ ] GGUF / 4-bit quantization of the released SFT-10.2 export (the November arm already has a q4_k_m test; see the report)
- [ ] public evaluation runner for reproducible 610 / external results
- [ ] red-team and policy document
- [ ] same-`b2` restart control and seed study (open items in the technical report)
- [ ] package other arms (V5 clean, V11, V7d, V19)
