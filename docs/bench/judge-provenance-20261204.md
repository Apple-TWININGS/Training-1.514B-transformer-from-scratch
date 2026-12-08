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

## 2026-12-09 补充：Qwen2.5-7B 的「分数不一致」解释

- 我们只对 Qwen2.5-7B 做过**一次** LoRA（73k 象屿 + 8k replay），不存在“旧 v 系列 LoRA”。
- 榜面出现 344 / 415 / 482 / 549 四个数，来源不同：
  - **344** = `board610.json`（规则 v5.6+patch）当前规则分 ← 引用这个
  - **415** = 账本「610（语义）」列，DeepSeek 语义重判
  - **482** = 1123 之前的旧 prompt 规则分（已废弃口径，**不可与 344 比较**）
  - **549** = `board_merged.json` 的语义重判分（与规则分不可混排）
- 已处理：`board_merged.json` 每行补 `judge_id`；Qwen2.5-7B 两行改名带口径（语义549 / 语义541），旧 482 标注为不可比。
