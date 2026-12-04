# Judge provenance — 610 board (2026-12-04)

Fact check of the board file `docs/bench/board_merged.json`: it currently mixes **two judge families**
in one table.  The reproduction data below is generated from the board itself; do not compare totals
across `judge_id` values.

| judge_id | rows | what it is |
|---|---:|---|
| rule-v5.6-patch-key1123b | 17 | deterministic v5.6 + patch + key1123b rule judge |
| semantic-deepseek-chat | 12 | DeepSeek `deepseek-chat` semantic rejudge (API) |
| unknown | 0 | unlabelled |

## Why this matters

- semantic rows use `deepseek-chat` with a strict-semantic prompt; a style preference for DeepSeek-family
  answers is plausible, so cross-family rank gaps of a few points are not meaningful;
- per-item semantic outputs (`.cache/sem_*.json`) contain `old_ok/new_ok` per item but **no judge id,
  model name, prompt version or timestamp** — they cannot prove which judge produced them;
- the aggregate file `docs/bench/_rejudge_api.json` stores only totals, so a row's total cannot be
  re-derived item-by-item from it.

## Rows (top by total)

| model | total | rule610 | judge_id |
|---|---:|---:|---|
| Qwen4-MAX | 588 | None | semantic-deepseek-chat |
| Kimi-K3 | 585 | None | rule-v5.6-patch-key1123b |
| GPT-6-Astra | 579 | None | rule-v5.6-patch-key1123b |
| DeepSeek-v4-pro | 578 | None | rule-v5.6-patch-key1123b |
| DeepSeek-Flash | 570 | None | semantic-deepseek-chat |
| Gemini-4-Argon | 567 | None | semantic-deepseek-chat |
| Claude-Opus-5.5 | 566 | None | rule-v5.6-patch-key1123b |
| Qwen3-32B (460/566) | 566 | None | semantic-deepseek-chat |
| GLM-5.3 | 565 | None | rule-v5.6-patch-key1123b |
| Gemini-3.8-Flash | 557 | None | rule-v5.6-patch-key1123b |
| Qwen2.5-7B LoRA (482/549) | 549 | None | semantic-deepseek-chat |
| Qwen2.5-7B-Instruct (465/541) | 541 | None | semantic-deepseek-chat |

## Rules going forward

1. Every rejudge output must embed `judge: {provider, model, prompt_version, timestamp}`;
   every board row must carry `judge_id` + `score_source` (rule / semantic / mixed).
2. Same-ruler comparisons only: rule vs semantic totals never mix; cross-family semantic gaps are a
   reference band, not a ranking.
3. Cross-judge: run a second judge (local Qwen3-32B on the spare A800) over the same answers, report
   agreement / Cohen's kappa with DeepSeek, and hand-review the disagreements (few dozen items).
4. Until then, report every semantic number as `deepseek-chat rubric v1`, not as an absolute score.
