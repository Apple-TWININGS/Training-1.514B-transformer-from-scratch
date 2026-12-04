# True empathy short dialogues (SFT only, 2026-12-04)

- File: `sft/eq_empathy_short_1000_20261204.jsonl` — **1000** rows, user/assistant messages.
- Source: `.cache/021_assets/api_gen/eq_action2.jsonl` (2,000 rows; second-person action responses).
- Filter: prompt 20–400 chars, answer 30–160 chars, exact-prompt dedupe, deterministic shuffle.
- **Not part of the CPT corpus**; do not add to `extra_zh_story` or any knowledge bucket.

Use as a low-frequency block in SFT (e.g. 500–1,000 rows, 1–2 epochs) to teach
validation → concrete small action → optional open question, without long-form Zhihu style.