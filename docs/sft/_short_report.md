# 短答案清理（2026-10-31）

输入 `docs/sft/buckets_fixed/` → 输出 `docs/sft/buckets_final/`

| 桶 | 阈值 | 原条数 | 保留 | 删除 |
|---|---|---|---|---|
| `cont_persona` | — | 630 | 630 | 0 |
| `sft_code` | — | 4,426 | 4,426 | 0 |
| `sft_creative` | — | 320 | 320 | 0 |
| `sft_debug` | — | 1,495 | 1,495 | 0 |
| `sft_kb_baike` | 30 | 14,999 | 13,393 | 1606 |
| `sft_kb_facts` | — | 45,219 | 45,219 | 0 |
| `sft_kb_med` | 60 | 1,500 | 1,495 | 5 |
| `sft_kb_psy` | 30 | 1,500 | 1,500 | 0 |
| `sft_life_kb` | — | 76 | 76 | 0 |
| `sft_life_kb_gen` | 30 | 1,453 | 1,453 | 0 |
| `sft_notes` | 30 | 1,425 | 1,424 | 1 |
| `sft_notes_bili` | 60 | 391 | 391 | 0 |
| `sft_notes_html` | 60 | 1,134 | 1,134 | 0 |
| `sft_persona` | — | 1,536 | 1,536 | 0 |
| `sft_persona_home` | — | 48 | 48 | 0 |
| `sft_recipe` | — | 202 | 202 | 0 |
| `sft_safety` | — | 299 | 299 | 0 |
| `sft_tool` | — | 453 | 453 | 0 |

总计 77,106 → **75,494** 条（删 1,612）

> 人设/创作/工具/facts 的短答案是**故意的**，没有删；`sft_code`、`sft_debug` 长短与正确性无关，也没有动。