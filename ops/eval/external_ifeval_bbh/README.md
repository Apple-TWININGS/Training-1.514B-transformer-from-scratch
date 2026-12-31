# External IFEval / BBH evaluation scripts (2026-12-21)

These are working copies of the scripts used in `.cache/external_ifeval_bbh/`.

- `gen_ifeval_adaptive.py`: remote 051 generator for V16 IFEval (3 sharded workers, adaptive max_new budgets, official raw prompts).
- `gen_external.py`: remote 051 generator for V15 BBH (fixed 27x20 stratified subset, suffix `\nAnswer:`).
- `score_ifeval.py`: merges the 3 IFEval shards, validates 541 ids/prompts, runs the unmodified official Google `evaluation_lib` strict/loose checks. Expects the working directory/structure of `.cache/external_ifeval_bbh/` (or adjust ROOT).
- `score_bbh.py`: deterministic BBH scoring with both the extended answer-format extractor (headline) and an lm-eval zeroshot flexible-extract replication.
- `start_adaptive_ifeval.sh`: launches the 3 IFEval shards on 051.

Data, source hashes, manifests, raw outputs and scored outputs were archived under `docs/_archive/20261231/artifacts/external-ifeval-bbh-20261221/`; that archive was deleted on 2026-12-31 per user request (no archive retained). The report is `docs/bench/external-ifeval-bbh-20261221.md`.
