# SFT 语料泄漏审计（2026-12-15）

口径：问题文本去标点/空白后，完全重复，或 char 6-gram Jaccard≥0.5；另记包含（评测问题长度≥8 且出现在语料问题中）。

## mix_v7_deleak_factfix.jsonl
- 行数：195838
- 对 610（607 题）：exact=0 near=1904 contain=0
  - [near0.66] 语料: 可用工具：get_weather(city) 查天气；convert_currency(amount, from, to) 换汇；searc ｜ 评测: 可用工具：get_weather(city) 查天气；convert_currency(amount, from, to) 换汇；searc
  - [near0.66] 语料: 可用工具：get_weather(city) 查天气；convert_currency(amount, from, to) 换汇；searc ｜ 评测: 可用工具：get_weather(city) 查天气；convert_currency(amount, from, to) 换汇；searc
  - [near0.63] 语料: 可用工具：get_weather(city) 查天气；convert_currency(amount, from, to) 换汇；searc ｜ 评测: 可用工具：get_weather(city) 查天气；convert_currency(amount, from, to) 换汇；searc
- 对 fact227（224 题）：exact=0 near=0 contain=0
- 对 open20（20 题）：exact=0 near=0 contain=0
- 对 open20_v2（22 题）：exact=0 near=0 contain=0

## fact_fix-20261215.jsonl
- 行数：572
- 对 610（607 题）：exact=0 near=0 contain=0
- 对 fact227（224 题）：exact=0 near=0 contain=0
- 对 open20（20 题）：exact=0 near=0 contain=0
- 对 open20_v2（22 题）：exact=0 near=0 contain=0

