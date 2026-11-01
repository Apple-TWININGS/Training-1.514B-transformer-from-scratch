# SFT 资产账（2026-10-30 盘点）

来源：仓库 `docs/`、`小模型语料/`、`E:\BaiduNetdiskDownload\_SFT_20261027`。
只统计 >200 KB 的文件（小样例/清单不算）。

## out/ 各臂混合包（同一批数据，多臂版本，不可相加）（**不可相加**，见下）

* 文件 54 个 · 合计 **2374.0 MB** · 条数合计 8,976,526

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `out\sft-qa5-clong.json` | 66.7 | 231,737 | 混合包 {sft:[...]} |
| `out\sft-qa5-v3novel.json` | 65.1 | 213,594 | 混合包 {sft:[...]} |
| `out\sft-qa5-v5.json` | 63.1 | 232,345 | 混合包 {sft:[...]} |
| `out\sft-qa5-v4xl.json` | 62.6 | 229,789 | 混合包 {sft:[...]} |
| `out\sft-qa5-v4.json` | 62.1 | 227,489 | 混合包 {sft:[...]} |
| `out\sft-qa5-v3multi.json` | 62.1 | 218,454 | 混合包 {sft:[...]} |
| `out\sft-qa5-v3know.json` | 61.6 | 217,454 | 混合包 {sft:[...]} |
| `out\sft-qa5-v7.json` | 61.5 | 234,205 | 混合包 {sft:[...]} |
| `out\sft-qa5-v6.json` | 61.1 | 248,145 | 混合包 {sft:[...]} |
| `out\sft-qa5-v3en100.json` | 60.5 | 221,954 | 混合包 {sft:[...]} |
| `out\sft-qa5-v3kao.json` | 60.3 | 218,969 | 混合包 {sft:[...]} |
| `out\sft-qa5-v3place.json` | 59.8 | 216,669 | 混合包 {sft:[...]} |
| …另外 42 个 | | | |

## 医疗问答数据集一共135万条

* 文件 1 个 · 合计 **1969.5 MB** · 条数合计 1,358,092

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `医疗问答数据集一共135万条\数据集\alpaca_zh_demo.json` | 1969.5 | 1,358,092 | JSON 数组 |

## 百科问答-150万

* 文件 2 个 · 合计 **1591.2 MB** · 条数合计 1,470,142

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `百科问答-150万\百科类问答json版\baike_qa_train.json` | 1542.6 | 1,425,170 | jsonl/文本 |
| `百科问答-150万\百科类问答json版\baike_qa_valid.json` | 48.5 | 44,972 | jsonl/文本 |

## history/（会话记录，不是 SFT 数据）

* 文件 169 个 · 合计 **1374.2 MB** · 条数合计 348,323

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `history\session-6202ea97\session.v4.jsonl` | 269.7 | 73,452 | jsonl/文本 |
| `history\session-6202ea97\subagents\a4e18b9c-6878-4fe0-98b3-f5775e20e527\session.v4.jsonl` | 262.0 | 71,026 | jsonl/文本 |
| `history\session-6202ea97\subagents\914c6120-f470-4346-baa2-b0c943f0bfae\session.v4.jsonl` | 255.6 | 69,096 | jsonl/文本 |
| `history\session-6202ea97\subagents\ddd302e8-6dcf-4e22-b0b3-f975ff89e60f\session.v4.jsonl` | 247.6 | 66,530 | jsonl/文本 |
| `history\session-6202ea97\subagents\af3733a0-8017-410c-9f0d-6a1f9589af53\session.v4.jsonl` | 16.3 | 4,410 | jsonl/文本 |
| `history\session-6202ea97\subagents\3bb4440d-d31d-4817-aff3-983fe1383a69\session.v4.jsonl` | 8.3 | 2,159 | jsonl/文本 |
| `history\session-6202ea97\subagents\955d6765-1766-407e-bdc2-978cf59ba88a\session.v4.jsonl` | 6.1 | 1,230 | jsonl/文本 |
| `history\session-6202ea97\subagents\ce0138a5-9267-427b-8762-dfc3fdf3537f\session.v4.jsonl` | 6.1 | 1,869 | jsonl/文本 |
| `history\session-6202ea97\subagents\99ccd683-3008-446b-b31d-9afcbd5787b1\session.v4.jsonl` | 6.0 | 1,474 | jsonl/文本 |
| `history\session-6202ea97\subagents\a4016d7a-b55f-41ae-aa28-4fc1ea861a77\session.v4.jsonl` | 5.5 | 1,279 | jsonl/文本 |
| `history\session-6202ea97\subagents\e41129c9-b984-4266-8798-e14b59a03226\session.v4.jsonl` | 5.2 | 1,470 | jsonl/文本 |
| `history\session-6202ea97\subagents\86574fcc-30cb-4cb4-94eb-e8549d191cc1\session.v4.jsonl` | 5.0 | 1,105 | jsonl/文本 |
| …另外 157 个 | | | |

## out/ 其它产出

* 文件 16 个 · 合计 **331.4 MB** · 条数合计 1,231,812

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `out\sft-qa5.json` | 58.0 | 208,454 | 混合包 {sft:[...]} |
| `out\frozen\sft-qa5-r31.json` | 56.9 | 202,912 | 混合包 {sft:[...]} |
| `out\sft-qa5.bak-r30-20261011-1919.json` | 54.8 | 193,333 | 混合包 {sft:[...]} |
| `out\sft-qa5.bak-20261011-1557.json` | 50.9 | 179,343 | 混合包 {sft:[...]} |
| `out\sft-merged.json` | 15.9 | 62,550 | 混合包 {sft:[...]} |
| `out\sft-merged.bak-r30-20261011-1919.json` | 15.7 | 61,504 | 混合包 {sft:[...]} |
| `out\sft-merged.bak-20261011-1557.json` | 15.3 | 60,235 | 混合包 {sft:[...]} |
| `out\sft-cont-data.json` | 12.9 | 59,348 | 混合包 {sft:[...]} |
| `out\sft-cont-data.bak-r30-20261011-1919.json` | 12.7 | 58,302 | 混合包 {sft:[...]} |
| `out\sft-cont-data.bak-20261011-1557.json` | 12.4 | 57,033 | 混合包 {sft:[...]} |
| `out\sft-merged-r16.json` | 11.7 | 45,051 | 混合包 {sft:[...]} |
| `out\sft-merged.v2-17632-round1-2训练用.json` | 6.0 | 17,632 | 混合包 {sft:[...]} |
| …另外 4 个 | | | |

## _k12_work

* 文件 15 个 · 合计 **57.3 MB** · 条数合计 29,805

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `_k12_work\k12textbook\textbook.jsonl` | 23.8 | 224 | jsonl/文本 |
| `_k12_work\remote_out\text\语文.jsonl` | 5.3 | 2,900 | jsonl/文本 |
| `_k12_work\remote_out\bench_questions.jsonl` | 4.2 | 11,941 | jsonl/文本 |
| `_k12_work\remote_out\text\政治.jsonl` | 3.8 | 2,388 | jsonl/文本 |
| `_k12_work\remote_out\text\英语.jsonl` | 3.4 | 1,822 | jsonl/文本 |
| `_k12_work\remote_out\text\数学.jsonl` | 2.7 | 1,902 | jsonl/文本 |
| `_k12_work\remote_out\text\历史.jsonl` | 2.6 | 1,378 | jsonl/文本 |
| `_k12_work\remote_out\text\计算机.jsonl` | 2.2 | 1,151 | jsonl/文本 |
| `_k12_work\remote_out\text\物理.jsonl` | 2.1 | 1,131 | jsonl/文本 |
| `_k12_work\remote_out\text\生物.jsonl` | 1.9 | 885 | jsonl/文本 |
| `_k12_work\remote_out\text\化学.jsonl` | 1.5 | 811 | jsonl/文本 |
| `_k12_work\remote_out\text\美术.jsonl` | 1.4 | 923 | jsonl/文本 |
| …另外 3 个 | | | |

## sft

* 文件 19 个 · 合计 **31.5 MB** · 条数合计 57,061

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `sft\n336_s2.json` | 4.3 | 6,574 | 混合包 {sft:[...]} |
| `sft\lesson9_safe.json` | 3.1 | 4,750 | 混合包 {sft:[...]} |
| `sft\n336_s5.json` | 2.9 | 4,430 | 混合包 {sft:[...]} |
| `sft\n336_s17.json` | 2.5 | 6,604 | 混合包 {sft:[...]} |
| `sft\n336_s14.json` | 2.2 | 4,262 | 混合包 {sft:[...]} |
| `sft\n336_s11.json` | 2.2 | 4,070 | 混合包 {sft:[...]} |
| `sft\n336_s10.json` | 2.1 | 3,732 | 混合包 {sft:[...]} |
| `sft\n336_s8.json` | 1.8 | 2,807 | 混合包 {sft:[...]} |
| `sft\n336_s9.json` | 1.8 | 3,145 | 混合包 {sft:[...]} |
| `sft\n336_s3.json` | 1.2 | 2,494 | 混合包 {sft:[...]} |
| `sft\n336_s16.json` | 1.1 | 1,512 | 混合包 {sft:[...]} |
| `sft\n336_s4.json` | 1.0 | 2,317 | 混合包 {sft:[...]} |
| …另外 7 个 | | | |

## doc-index

* 文件 13 个 · 合计 **26.3 MB** · 条数合计 344,158

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `doc-index\_tok65k.json` | 5.3 | 326,711 | jsonl/文本 |
| `doc-index\code_sft_projects.json` | 3.2 | 2,169 | 混合包 {sft:[...]} |
| `doc-index\code_sft_clean.json` | 3.2 | 2,386 | 混合包 {sft:[...]} |
| `doc-index\code_sft_ascii.json` | 2.6 | 2,194 | 混合包 {sft:[...]} |
| `doc-index\doc_sft_v3.json` | 2.5 | 2,940 | 混合包 {sft:[...]} |
| `doc-index\doc_sft_v4.json` | 2.3 | 2,880 | 混合包 {sft:[...]} |
| `doc-index\doc_sft_v2.json` | 2.0 | 2,280 | 混合包 {sft:[...]} |
| `doc-index\go_teacher_raw.jsonl` | 1.6 | 565 | jsonl/文本 |
| `doc-index\go_teacher_clean.json` | 0.9 | 244 | 混合包 {sft:[...]} |
| `doc-index\doc_sft.json` | 0.8 | 1,110 | 混合包 {sft:[...]} |
| `doc-index\code_sft_go.json` | 0.8 | 677 | 混合包 {sft:[...]} |
| `doc-index\index.json` | 0.7 | 1 | jsonl/文本 |
| …另外 1 个 | | | |

## _local_models

* 文件 2 个 · 合计 **9.8 MB** · 条数合计 303,283

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `_local_models\Qwen2.5-0.5B-Instruct\tokenizer.json` | 7.0 | 303,282 | jsonl/文本 |
| `_local_models\Qwen2.5-0.5B-Instruct\vocab.json` | 2.8 | 1 | jsonl/文本 |

## gpu-training

* 文件 3 个 · 合计 **9.1 MB** · 条数合计 19,717

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `gpu-training\logs\M500\M500.jsonl` | 3.5 | 7,783 | jsonl/文本 |
| `gpu-training\logs\M500L\M500L.jsonl` | 3.5 | 7,783 | jsonl/文本 |
| `gpu-training\logs\N336\N336.jsonl` | 2.2 | 4,151 | jsonl/文本 |

## sft-wikidata.json

* 文件 1 个 · 合计 **8.8 MB** · 条数合计 43,403

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `sft-wikidata.json` | 8.8 | 43,403 | 混合包 {sft:[...]} |

## sessions

* 文件 1 个 · 合计 **2.4 MB** · 条数合计 74,951

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `sessions\session-log-2026-10-26.json` | 2.4 | 74,951 | jsonl/文本 |

## bench

* 文件 1 个 · 合计 **2.0 MB** · 条数合计 52,250

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `bench\answers.json` | 2.0 | 52,250 | jsonl/文本 |

## evidence-20261028

* 文件 2 个 · 合计 **1.1 MB** · 条数合计 48,719

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `evidence-20261028\wd_museum_items.json` | 0.8 | 30,932 | jsonl/文本 |
| `evidence-20261028\wd_whs.json` | 0.4 | 17,787 | jsonl/文本 |

## evidence-20261030

* 文件 1 个 · 合计 **0.7 MB** · 条数合计 16,177

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `evidence-20261030\physchem_books_inventory.json` | 0.7 | 16,177 | jsonl/文本 |

## sft-city-bj.json

* 文件 1 个 · 合计 **0.4 MB** · 条数合计 1,837

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `sft-city-bj.json` | 0.4 | 1,837 | 混合包 {sft:[...]} |

## _lesson9

* 文件 1 个 · 合计 **0.3 MB** · 条数合计 1,500

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `_lesson9\lesson9_core.json` | 0.3 | 1,500 | 混合包 {sft:[...]} |

## _lesson3

* 文件 1 个 · 合计 **0.2 MB** · 条数合计 1,046

| 文件 | MB | 条数 | 类型 |
|---|---|---|---|
| `_lesson3\lesson3_mix.jsonl` | 0.2 | 1,046 | jsonl/文本 |

**总计 7790 MB**
