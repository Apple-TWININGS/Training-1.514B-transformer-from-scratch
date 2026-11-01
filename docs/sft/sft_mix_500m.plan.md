# SFT 混合配方（500M）

目标 5,000,000 token · 输出 `sft_mix_500m.jsonl` · 按 repeat 加权采样

配比合计 5,000,000 token

| 桶 | 组 | 条数 | 现有 token | 目标 token | repeat |
|---|---|---|---|---|---|
| `sft_code` | capability | 4,428 | 2,418,495 | 999,600 | 1.0 |
| `sft_notes_html` | knowledge | 1,146 | 361,895 | 900,000 | 2.49 |
| `sft_kb_baike` | knowledge | 14,999 | 1,063,712 | 600,000 | 1.0 |
| `sft_kb_facts` | knowledge | 45,240 | 385,696 | 500,000 | 1.3 |
| `sft_debug` | capability | 1,498 | 626,923 | 400,400 | 1.0 |
| `sft_notes` | knowledge | 1,608 | 515,413 | 400,000 | 1.0 |
| `sft_life_kb_gen` | life | 1,453 | 89,163 | 299,950 | 3.36 |
| `sft_persona` | voice | 1,573 | 47,101 | 252,000 | 5.35 |
| `sft_creative` | voice | 338 | 12,321 | 148,500 | 12.05 |
| `sft_notes_bili` | knowledge | 391 | 128,011 | 100,000 | 1.0 |
| `sft_kb_med` | domain | 1,500 | 303,500 | 100,000 | 1.0 |
| `sft_kb_psy` | domain | 1,500 | 73,951 | 100,000 | 1.35 |
| `sft_tool` | format | 557 | 16,891 | 100,000 | 5.92 |
| `sft_recipe` | life | 202 | 4,746 | 50,050 | 10.55 |
| `sft_persona_home` | voice | 48 | 1,768 | 49,500 | 28.0 |

> `repeat` = 该桶每条平均被采样次数。人设桶 repeat 偏高是**故意**的：语气锚点靠重复，不靠加数据。