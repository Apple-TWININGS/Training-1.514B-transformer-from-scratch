# Cross-judge pilot: DeepSeek vs Kimi (2026-12-04)

Same archived answers, two semantic judges with the same strict rubric. 40–60 items per model
(first 20–30 v3, 10–20 tool, 10 supp); DeepSeek `deepseek-chat` (temp 0) and Kimi `kimi-k2.6`
(temp 1 — this model rejects temp 0; batch 4, backoff on 429).

| model under test | DeepSeek judge | Kimi judge | agreement |
|---|---:|---:|---:|
| deepseek-v4-pro (60) | 49/60 | 49/60 | 60/60 (100%) |
| kimi-k3 (40) | 34/40 (85.0%) | 37/40 (92.5%) | 37/40 (92.5%) |

Reading:

- no evidence of a large DeepSeek self-preference on DeepSeek answers in this sample;
- Kimi judge gives Kimi-K3 **+3/40** versus the DeepSeek judge — a mild same-family lift, not a 100-point effect;
- the 610 board's mixed-judge caveat still stands: these are 40–60-item samples, not the full 610;
- `kimi-k2.6` requires `temperature=1`, batch ≤4 for stable JSON, and 429 backoff.

Next (needs no GPU): full 8-model × 610 run with both judges, per-item κ, and human review of
disagreements. 021 can therefore be shut down; cross-judge runs from this workstation.