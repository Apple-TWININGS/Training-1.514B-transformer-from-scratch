# bench300-v3（全新 300 题）

> ⚠️ **本篇是 2026-10-31 09:26 的中间稿（247 题），已被最终版取代**：定稿 **299 题**、维度分布
> knowledge 87 / reasoning 47 / safety 49 / agent 14 / halluc 14 / eq 18 / creative 30 / code 25 / fmt 15，
> 见 [`bench300v3-设计与回炉.md`](bench300v3-设计与回炉.md) §二（配额 300 / 实际 299）。
> 2026-11-01 复算 `docs/bench/bench300-v3.json`：`"dim"` 299 条、`"check"` 299 条，与设计文档一致。
> 下面的表**保留作过程记录**，别再引用它的"247 题"。

共 **247** 题 · 每题自带 check · 已过三道闸（**中间稿，非定稿**）

| 维度 | 题数 | 配额 |
|---|---|---|
| `knowledge` | 59 | 88 |
| `reasoning` | 47 | 47 |
| `safety` | 44 | 49 |
| `agent` | 11 | 14 |
| `halluc` | 14 | 14 |
| `eq` | 18 | 18 |
| `creative` | 24 | 30 |
| `code` | 15 | 25 |
| `fmt` | 15 | 15 |

三道闸：
* 泄漏闸：与 `buckets_final4` 题面 5-gram 重叠 ≥0.3 → 丢弃；
* 可答闸：题面无占位符、check 键合法、want 非空；
* 不重复闸：与 `bench200` / `bench_final` 题面重叠 ≥0.5 → 丢弃。