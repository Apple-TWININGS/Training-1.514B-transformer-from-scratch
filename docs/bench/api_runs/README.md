# API 610 答卷归档

## Gemini-4-Argon（runapi，2026-11-25）
- `argon_610.jsonl` — 610 题完整答卷（语义判分用）
- `gemini4argon_610_raw.jsonl` — 原始返回
- `gemini4argon_fails.jsonl` — 169 条失败/重试
- `gemini_blocked_items.json` — 26 条被中转安全过滤器拒绝的题
- `gemini4argon_score*.json` — 三次判分快照（rule/semantic/分维）
- 最终：**严格 semantic 541 / 拒答计分 567**（rule 468）

口径见 `docs/bench/DeepSeek重判-20261126.md`。
