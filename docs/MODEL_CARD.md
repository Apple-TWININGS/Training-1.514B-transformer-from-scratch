# Laniakea-1.5B model cards

Two checkpoints are released on Hugging Face, both using the `Qwen3ForCausalLM` weight layout with the Laniakea 65k tokenizer and MIT licence. Their configs use a custom `model_type: laniakea` and a small in-repo `LaniakeaConfig`/`LaniakeaForCausalLM` wrapper, so **loading requires `trust_remote_code=True`**. This keeps the repos from carrying the automatic Hub `qwen3` architecture tag.

- **Main release — SFT-10.2 final:** [`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch). Raw 233,000-step from-scratch base + 6,000 SFT steps; 610-v3 333, 610-v3en 334. This is the baseline model card.
- **Additional general release — SFT-Soup-from-scratch:** [`WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch). A linear weight merge of SFT-10.2 final (0.40) with five specialists (V31 knowledge, V31 format, V32 agent+code, V33-DPO2, V28 English; 0.12 each), with no further training. 610-v3 351, 610-v3en 354, general140_v25 85/140. See the [SFT-Soup release report](bench/sft-soup-release-20261230.md).

This file previously held the 2026-12-17 OSS-1.5B-v5-clean (V5 clean) card; that card is **historical** and is archived at [`docs/_archive/MODEL_CARD-v5-clean-20261217.md`](_archive/MODEL_CARD-v5-clean-20261217.md). V5 clean remains an internal same-ruler comparison baseline (610 rule 330 / older semantic 361); its weights are not redistributed on Hugging Face.

- [Technical report](../paper/paper.pdf)
- [SFT-10.1/10.2 audit](audit/sft10-1-sft10-2-20261225.md)
- [SFT-Soup release report](bench/sft-soup-release-20261230.md)
