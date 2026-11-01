# SFT 资产盘点（2026-10-30）

三个来源：仓库 `docs/`、`小模型语料/`、`E:\BaiduNetdiskDownload\_SFT_20261027`。
共 599 个文件；条数带 ~ 的是按 2 MB 采样外推的。

| 来源 | 文件 | 大小 MB | 条数 | schema |
|---|---|---|---|---|
| _SFT_20261027 | `医疗问答数据集一共135万条\数据集\alpaca_zh_demo.json` | 1969.50 | 7,377,103 | 纯文本 |
| _SFT_20261027 | `百科问答-150万\百科类问答json版\baike_qa_train.json` | 1542.63 | 1,568,945 | 其它键：answer,category,desc,qid,title |
| docs | `history\session-6202ea97\session.v4.jsonl` | 269.74 | 40,737 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\a4e18b9c-6878-4fe0-98b3-f5775e20e527\session.v4.jsonl` | 262.04 | 39,571 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\914c6120-f470-4346-baa2-b0c943f0bfae\session.v4.jsonl` | 255.56 | 38,592 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\ddd302e8-6dcf-4e22-b0b3-f975ff89e60f\session.v4.jsonl` | 247.61 | 37,392 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `out\sft-qa5-clong.json` | 66.72 | 488,094 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3novel.json` | 65.11 | 476,319 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v5.json` | 63.06 | 461,318 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v4xl.json` | 62.61 | 458,050 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v4.json` | 62.14 | 454,586 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3multi.json` | 62.13 | 454,539 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3know.json` | 61.60 | 450,640 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v7.json` | 61.50 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v6.json` | 61.12 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v3en100.json` | 60.46 | 442,325 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3kao.json` | 60.28 | 441,010 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3place.json` | 59.81 | 437,546 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3struct.json` | 59.78 | 437,335 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3sub.json` | 59.74 | 437,042 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v5x48.json` | 59.36 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v3zaoju.json` | 59.33 | 434,045 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3fmt.json` | 59.11 | 432,474 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3bjfood.json` | 58.89 | 430,815 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3eng.json` | 58.66 | 429,193 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3docs.json` | 58.64 | 429,043 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3ctech.json` | 58.63 | 428,954 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v5x24.json` | 58.57 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v3ccom.json` | 58.53 | 428,204 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3yuwen.json` | 58.14 | 425,362 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3wordprob.json` | 58.09 | 424,982 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3paraphrase.json` | 58.08 | 424,912 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3compare.json` | 58.07 | 424,814 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3m250voice.json` | 58.06 | 424,738 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5.json` | 58.00 | 424,323 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v3ctl.json` | 56.92 | 416,402 | 行不是合法 JSON |
| 小模型语料 | `out\frozen\sft-qa5-r31.json` | 56.91 | 416,369 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5.bak-r30-20261011-1919.json` | 54.78 | 400,758 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5.bak-20261011-1557.json` | 50.86 | 372,111 | 行不是合法 JSON |
| _SFT_20261027 | `百科问答-150万\百科类问答json版\baike_qa_valid.json` | 48.52 | 48,623 | 其它键：answer,category,desc,qid,title |
| 小模型语料 | `out\sft-qa5-r23.json` | 37.61 | 284,543 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-r22.json` | 37.44 | 283,274 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-r21.v2.json` | 37.43 | 283,169 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-r21.v1.json` | 37.33 | 282,444 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v4k3.json` | 35.30 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-r20.json` | 34.93 | 264,247 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-r19.json` | 30.89 | 233,734 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-r18.json` | 30.12 | 227,900 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-r17.json` | 29.11 | 220,238 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-r16.json` | 27.88 | 210,960 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v19.json` | 24.99 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `_k12_work\k12textbook\textbook.jsonl` | 23.81 | 251 | 其它键：content,data_type,id,language,subset |
| 小模型语料 | `out\sft-qa5-v18.json` | 23.13 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v13.json` | 20.38 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v17.json` | 20.37 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v18-old7batch.json` | 20.37 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v14.json` | 20.35 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v17-old4batch.json` | 20.35 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v15.json` | 20.29 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v16.json` | 20.28 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v12.json` | 18.55 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v11.json` | 17.78 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v10.json` | 17.09 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v9.json` | 17.04 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-qa5-v8.json` | 16.82 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\af3733a0-8017-410c-9f0d-6a1f9589af53\session.v4.jsonl` | 16.29 | 2,301 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `out\sft-merged.json` | 15.90 | 120,325 | 行不是合法 JSON |
| 小模型语料 | `out\sft-merged.bak-r30-20261011-1919.json` | 15.67 | 118,584 | 行不是合法 JSON |
| 小模型语料 | `out\sft-merged.bak-20261011-1557.json` | 15.34 | 116,023 | 行不是合法 JSON |
| 小模型语料 | `out\sft-qa5-v4dd.json` | 15.05 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-cont-data.json` | 12.95 | 107,435 | 行不是合法 JSON |
| 小模型语料 | `out\sft-cont-data.bak-r30-20261011-1919.json` | 12.72 | 105,526 | 行不是合法 JSON |
| 小模型语料 | `out\sft-cont-data.bak-20261011-1557.json` | 12.38 | 102,718 | 行不是合法 JSON |
| 小模型语料 | `out\sft-merged-r16.json` | 11.70 | 88,545 | 行不是合法 JSON |
| 小模型语料 | `sft-wikidata.json` | 8.76 | 382,445 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\3bb4440d-d31d-4817-aff3-983fe1383a69\session.v4.jsonl` | 8.33 | 1,579 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_local_models\Qwen2.5-0.5B-Instruct\tokenizer.json` | 7.03 | 333,174 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\955d6765-1766-407e-bdc2-978cf59ba88a\session.v4.jsonl` | 6.13 | 824 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\ce0138a5-9267-427b-8762-dfc3fdf3537f\session.v4.jsonl` | 6.06 | 1,329 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\99ccd683-3008-446b-b31d-9afcbd5787b1\session.v4.jsonl` | 6.03 | 1,325 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `out\sft-merged.v2-17632-round1-2训练用.json` | 5.96 | 45,098 | 行不是合法 JSON |
| 小模型语料 | `out\sft-merged.STALE-20261009-1338.json` | 5.88 | 44,490 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\a4016d7a-b55f-41ae-aa28-4fc1ea861a77\session.v4.jsonl` | 5.52 | 939 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_k12_work\remote_out\text\语文.jsonl` | 5.31 | 5,578 | 其它键：book,page,stage,subject,text |
| docs | `doc-index\_tok65k.json` | 5.26 | 304,489 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\e41129c9-b984-4266-8798-e14b59a03226\session.v4.jsonl` | 5.17 | 1,201 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\86574fcc-30cb-4cb4-94eb-e8549d191cc1\session.v4.jsonl` | 5.03 | 643 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\29828ebe-e71f-4550-b36c-8760d063d2e9\session.v4.jsonl` | 4.81 | 582 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\9e2d439d-023f-4a31-923e-759048488cd5\session.v4.jsonl` | 4.55 | 1,118 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\6c9d0dc8-f9c2-46db-a8b5-921ca1dcf9be\session.v4.jsonl` | 4.45 | 1,087 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\e0c2648a-e69f-4639-8cc7-cdcb2a4b7b77\session.v4.jsonl` | 4.38 | 829 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s2.json` | 4.33 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\bc4a59ff-0ea9-4481-8e25-98d6a46d5147\session.v4.jsonl` | 4.31 | 814 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_k12_work\remote_out\bench_questions.jsonl` | 4.24 | 15,370 | question/answer |
| docs | `history\session-6202ea97\subagents\eadc0119-86dd-4eb0-a27b-4782a8b3481d\session.v4.jsonl` | 4.23 | 662 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\04390164-36dd-4ddf-880d-db9b857868f5\session.v4.jsonl` | 4.18 | 487 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\12a278c6-4679-4017-8a06-3454ea5b6728\session.v4.jsonl` | 4.17 | 844 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\9b765bb4-1213-456c-b76e-a99726896260\session.v4.jsonl` | 4.17 | 518 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d9205040-a347-4262-8081-41c9430fbe81\session.v4.jsonl` | 4.05 | 989 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\4a226d8a-6944-49fa-99f2-d15c622002af\session.v4.jsonl` | 4.04 | 703 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d03a185a-9653-4c21-9c18-0fbfed56c323\session.v4.jsonl` | 4.04 | 990 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\c595da0a-58e1-4472-b3d7-d0bc17280a9a\session.v4.jsonl` | 4.03 | 625 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\dec564de-4431-4f44-9877-9f652b8728d5\session.v4.jsonl` | 3.81 | 1,384 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\a2ec51e5-4d20-4fdc-aed2-a0aebb53e8bc\session.v4.jsonl` | 3.80 | 591 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_k12_work\remote_out\text\政治.jsonl` | 3.80 | 4,000 | 其它键：book,page,stage,subject,text |
| docs | `history\session-6202ea97\subagents\9c7f2a9c-8bbd-4593-bd73-fb2d1600ad38\session.v4.jsonl` | 3.67 | 696 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\3b011909-ac38-4b77-9340-977f138c4e05\session.v4.jsonl` | 3.61 | 254 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\7105842e-c4d1-4ab2-8424-7e9f49eb1019\session.v4.jsonl` | 3.55 | 713 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\38a6cab8-f791-4743-89f5-19bb97f63bf8\session.v4.jsonl` | 3.52 | 209 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `gpu-training\logs\M500\M500.jsonl` | 3.46 | 8,815 | 其它键：clip,elapsed_min,eta_h,grad_norm,grad_norm_max |
| docs | `gpu-training\logs\M500L\M500L.jsonl` | 3.46 | 8,820 | 其它键：clip,elapsed_min,eta_h,grad_norm,grad_norm_max |
| 小模型语料 | `_k12_work\remote_out\text\英语.jsonl` | 3.41 | 3,727 | 其它键：book,page,stage,subject,text |
| docs | `history\session-6202ea97\subagents\2c93aa89-8ad4-48fd-bf22-95808aaca96e\session.v4.jsonl` | 3.31 | 633 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\1a42c9bf-965f-4309-9793-1279de37aca7\session.v4.jsonl` | 3.25 | 546 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\4b8e430a-3b27-4221-9992-3e36191ac44a\session.v4.jsonl` | 3.25 | 643 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\code_sft_projects.json` | 3.24 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\eddbcc04-45f7-4c15-82d9-16f6f818e2e8\session.v4.jsonl` | 3.22 | 604 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\code_sft_clean.json` | 3.19 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\6b67fb1b-96e3-4799-a715-ecbb8318816d\session.v4.jsonl` | 3.18 | 478 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\0c172c5a-36f4-40b9-91dd-12bd9491dad1\session.v4.jsonl` | 3.14 | 526 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d17e2087-116c-4dc6-b6dd-495c892609cd\session.v4.jsonl` | 3.12 | 851 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\lesson9_safe.json` | 3.11 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\4f286ab3-e6eb-40ac-bf7f-a662b627de8c\session.v4.jsonl` | 3.05 | 777 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\e2b83567-565d-4370-81e8-180cbb945292\session.v4.jsonl` | 2.97 | 691 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\0dad5409-3449-4b63-9d86-b1235e56c17b\session.v4.jsonl` | 2.95 | 721 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\53f3585e-b6f9-46ab-b78f-8a54afdaf2b5\session.v4.jsonl` | 2.94 | 538 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s5.json` | 2.92 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\500dd099-0394-4ff1-933c-92b543f88609\session.v4.jsonl` | 2.90 | 511 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\19621b30-117b-481d-81ca-261782ddb464\session.v4.jsonl` | 2.85 | 571 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d6f09c81-9f40-4b55-90e1-4ece3aa02996\session.v4.jsonl` | 2.83 | 535 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_local_models\Qwen2.5-0.5B-Instruct\vocab.json` | 2.78 | 1 | prompt/answer |
| 小模型语料 | `_k12_work\remote_out\text\数学.jsonl` | 2.73 | 3,298 | 其它键：book,page,stage,subject,text |
| docs | `history\session-6202ea97\subagents\ca85749d-708f-4096-a7ca-46e1e155f70a\session.v4.jsonl` | 2.69 | 385 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_k12_work\remote_out\text\历史.jsonl` | 2.65 | 1,627 | 其它键：book,page,stage,subject,text |
| docs | `history\session-6202ea97\subagents\f9ba7b0c-6710-4777-94d2-aa49fb715855\session.v4.jsonl` | 2.62 | 621 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\code_sft_ascii.json` | 2.58 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\69266897-edc3-4779-9570-671dfa06be01\session.v4.jsonl` | 2.58 | 736 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\aa6f2281-3fb9-4de0-9c0d-c39b3378d515\session.v4.jsonl` | 2.58 | 171 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\doc_sft_v3.json` | 2.55 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\17d01f99-62de-4b5b-ad2c-428cc74d5724\session.v4.jsonl` | 2.55 | 445 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s17.json` | 2.47 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\e214ebbb-d0cf-4a7a-8858-ce8a5de29b47\session.v4.jsonl` | 2.46 | 244 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\cb6d04c3-8f05-4173-a27a-48e4523a9736\session.v4.jsonl` | 2.45 | 164 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\4cc11329-a0bc-45ab-907d-3f23709efaae\session.v4.jsonl` | 2.42 | 620 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\37c8a13b-59e3-4f2e-88a7-fc9e1ac450a0\session.v4.jsonl` | 2.39 | 661 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\ad4caf98-1202-44b0-b5be-094290e93089\session.v4.jsonl` | 2.38 | 224 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sessions\session-log-2026-10-26.json` | 2.38 | 93,651 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\c41b07b2-c853-406b-9677-da01ee173d0e\session.v4.jsonl` | 2.37 | 830 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\doc_sft_v4.json` | 2.32 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `_k12_work\remote_out\text\计算机.jsonl` | 2.25 | 1,112 | 其它键：book,page,stage,subject,text |
| docs | `sft\n336_s14.json` | 2.22 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\62e2461f-7f96-46bd-a8b9-8e28f9e1d979\session.v4.jsonl` | 2.19 | 483 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\ccf3410f-a27b-4514-a5bf-b3bfdb177e6a\session.v4.jsonl` | 2.19 | 599 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `gpu-training\logs\N336\N336.jsonl` | 2.18 | 4,213 | 其它键：clip,elapsed_min,eta_h,grad_norm,grad_norm_max |
| docs | `history\session-6202ea97\subagents\7644b7da-8530-4bb9-80d8-aeb82913b993\session.v4.jsonl` | 2.18 | 234 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\a0f0b246-460c-488c-ae24-4443d83e3efe\session.v4.jsonl` | 2.18 | 209 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s11.json` | 2.18 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\6c141fe3-c2d5-4cef-a298-d0e1a63c062e\session.v4.jsonl` | 2.14 | 219 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\bc858799-8b83-4993-8636-3d46f7bfce2e\session.v4.jsonl` | 2.13 | 229 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\ebba1c9c-5325-44cf-8b58-d864daa08f65\session.v4.jsonl` | 2.13 | 399 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_k12_work\remote_out\text\物理.jsonl` | 2.09 | 200 | 其它键：book,page,stage,subject,text |
| docs | `sft\n336_s10.json` | 2.08 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\23695238-3354-425b-93c8-f0a6909e9b54\session.v4.jsonl` | 2.07 | 174 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\012635f2-d7e6-4dde-8d3f-909948f68ccb\session.v4.jsonl` | 2.03 | 151 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\aec0fdbb-f9a6-4c18-9a98-a3722a62c718\session.v4.jsonl` | 2.01 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\doc_sft_v2.json` | 1.97 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\258f6838-5a18-40db-a138-4c2a672d2a96\session.v4.jsonl` | 1.97 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\3dbc6ebe-4c8a-4f51-8853-aada271a846c\session.v4.jsonl` | 1.97 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `bench\answers.json` | 1.96 | 200 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\307edf1e-25e5-48dc-9612-7be1806daf35\session.v4.jsonl` | 1.93 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\82c2100d-40c6-469e-8882-66da4085e0b1\session.v4.jsonl` | 1.93 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_k12_work\remote_out\text\生物.jsonl` | 1.90 | 200 | 其它键：book,page,stage,subject,text |
| docs | `history\session-6202ea97\subagents\2f8f6f41-74e9-4b06-a60c-f190608c7bea\session.v4.jsonl` | 1.85 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\98889236-9adf-4ef4-8d50-836e3385048c\session.v4.jsonl` | 1.85 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\50786c11-9744-4ea5-a5d2-865e404118c8\session.v4.jsonl` | 1.84 | 160 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s8.json` | 1.84 | 1 | 混合包 {sft:[...]} |
| docs | `sft\n336_s9.json` | 1.83 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\0a3173f9-4933-488e-a66e-5af383a52066\session.v4.jsonl` | 1.82 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\19d6c807-8578-4222-89a4-2eb7bed59c66\session.v4.jsonl` | 1.80 | 191 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\b89ac1d2-54d4-4517-ae91-536e44ac1721\session.v4.jsonl` | 1.80 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\5a0316a5-89d3-433e-9578-414e82aa2818\session.v4.jsonl` | 1.79 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\43057f66-0a33-4c9d-bc9c-99de23611146\session.v4.jsonl` | 1.78 | 148 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\ec5df68d-fdac-466c-a853-00843ec4bcd9\session.v4.jsonl` | 1.78 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\c45333b4-fbc4-4620-a9bc-2a887fba2a8c\session.v4.jsonl` | 1.73 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\670aa5c7-4f2c-4b43-a5f7-db502e7d1a5d\session.v4.jsonl` | 1.69 | 189 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\27164a3e-c59b-4978-8969-ecb70dfcc2e2\session.v4.jsonl` | 1.68 | 195 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\4c082caa-188a-476c-b01e-91fc6c22f6e0\session.v4.jsonl` | 1.68 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\go_teacher_raw.jsonl` | 1.64 | 200 | 其它键：code,h,q |
| docs | `history\session-6202ea97\subagents\1b221a67-e057-46b2-999a-8f9932e8a192\session.v4.jsonl` | 1.64 | 179 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\26a602da-afd5-4744-9f66-412dae979ed3\session.v4.jsonl` | 1.59 | 51 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\811a9fa0-bd7b-4ce0-bb19-8f3993f393a6\session.v4.jsonl` | 1.59 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\48fd9912-a758-44e2-b5e3-ad5eb38d86a8\session.v4.jsonl` | 1.54 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\c131a260-4fb3-40ee-9a55-d8529fe18f58\session.v4.jsonl` | 1.54 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d5e19ce3-a5c6-4d42-9815-3fba3e3ecc88\session.v4.jsonl` | 1.54 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\49a5a8b0-6eb6-41ee-bd79-4e93bcbf28c5\session.v4.jsonl` | 1.51 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\1f6091cb-4eda-4c49-b878-d6ba290991cb\session.v4.jsonl` | 1.50 | 181 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\8be08877-b977-4302-8916-1a92e7bdecdf\session.v4.jsonl` | 1.50 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\af2fea00-5546-4bcf-b1cc-f787544b81d7\session.v4.jsonl` | 1.50 | 197 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_k12_work\remote_out\text\化学.jsonl` | 1.48 | 200 | 其它键：book,page,stage,subject,text |
| docs | `history\session-6202ea97\subagents\cc58a3d2-6433-4146-83c6-630a95981096\session.v4.jsonl` | 1.45 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_k12_work\remote_out\text\美术.jsonl` | 1.44 | 200 | 其它键：book,page,stage,subject,text |
| docs | `history\session-6202ea97\subagents\6f2427f5-976d-4fd4-b3f0-8218773d9c1c\session.v4.jsonl` | 1.43 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\dc0caf4b-a210-4f08-9be3-d08a3c26d321\session.v4.jsonl` | 1.41 | 119 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\17f10626-480f-4afa-bebb-56a385f891dd\session.v4.jsonl` | 1.39 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\49f7f392-97b4-48b7-aa0e-52137524b48d\session.v4.jsonl` | 1.37 | 111 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\b58dd87d-71bc-4c29-8e85-693bc143dcda\session.v4.jsonl` | 1.37 | 155 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\7df16961-178e-40a7-98c2-a24ab21d5bc6\session.v4.jsonl` | 1.35 | 169 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\399c4b50-2750-44f3-94ed-73b02cd218c2\session.v4.jsonl` | 1.31 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\5a1107b3-5c69-4fef-9669-890711f95cf5\session.v4.jsonl` | 1.31 | 166 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\f4f5d529-a55b-49e3-8cb5-8a582b00e1d8\session.v4.jsonl` | 1.28 | 104 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\9efd1442-4823-494d-9ddf-2ac4e9d17a17\session.v4.jsonl` | 1.27 | 163 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\0598bee0-b001-45a5-b5f8-117b2d142e49\session.v4.jsonl` | 1.24 | 136 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `out\sft-cont-data.BROKEN-5360.json` | 1.24 | 200 | 行不是合法 JSON |
| 小模型语料 | `_k12_work\remote_out\text\地理.jsonl` | 1.22 | 200 | 其它键：book,page,stage,subject,text |
| docs | `history\session-6202ea97\subagents\bb904ec8-87cc-4900-9e9a-6ea13c4c3f4d\session.v4.jsonl` | 1.19 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\79132e49-9e84-4bb2-b44c-b3d115c79a13\session.v4.jsonl` | 1.18 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\14b87972-f28c-4d1d-b3ac-bdfcb41b9b88\session.v4.jsonl` | 1.17 | 91 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\b37398b6-96f1-4d5b-9de6-e4d7feaf7a32\session.v4.jsonl` | 1.17 | 85 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s3.json` | 1.17 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\ac0c5457-f83f-4539-9c56-f73fbe5749e4\session.v4.jsonl` | 1.14 | 126 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\ab5b2819-a61d-41bc-8475-639aea9dd9d3\session.v4.jsonl` | 1.10 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s16.json` | 1.10 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\818e94c0-138e-4e41-855c-74e6c8adc129\session.v4.jsonl` | 1.07 | 98 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\a7fd63af-edc3-433a-b1c5-be07bab0df31\session.v4.jsonl` | 1.06 | 132 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\06ecdb1a-a2a7-4eeb-91c3-011db0bd7ff3\session.v4.jsonl` | 1.04 | 181 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s4.json` | 1.01 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\3816730d-251f-43e5-855f-544de96e6535\session.v4.jsonl` | 1.00 | 81 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\671b6377-5255-47ff-ad85-ab4754bbb14d\session.v4.jsonl` | 1.00 | 88 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\7f338db1-4f26-4c9e-a87c-b1111bbab1be\session.v4.jsonl` | 1.00 | 71 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\9f99f174-b9bf-475d-94d6-f95df03f520a\session.v4.jsonl` | 0.98 | 90 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\a77b67dc-6f7a-421f-aabf-bd7bdd2ad328\session.v4.jsonl` | 0.98 | 141 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\132e3675-e0b4-484b-8cd7-97bd646db966\session.v4.jsonl` | 0.97 | 153 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s12.json` | 0.96 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\e5e1ab27-bd86-4f11-8c28-2a16bec97d9c\session.v4.jsonl` | 0.95 | 80 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\97c9aa98-1379-4922-8c4b-da19c796b0a6\session.v4.jsonl` | 0.93 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\ec0ca9d1-fe78-4184-871e-ce2358747289\session.v4.jsonl` | 0.93 | 58 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\0095c00e-4e6e-49e0-9144-2e0dc3bf83a0\session.v4.jsonl` | 0.92 | 46 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s6.json` | 0.92 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\3a2a0315-72aa-487b-95d1-9438fb84d8d2\session.v4.jsonl` | 0.89 | 86 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s13.json` | 0.89 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\5eb74245-1cad-4656-a3af-7656c2be60d3\session.v4.jsonl` | 0.88 | 86 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\8f9993c0-510c-4c97-b6aa-c18303b1290c\session.v4.jsonl` | 0.88 | 199 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\go_teacher_clean.json` | 0.87 | 1 | 混合包 {sft:[...]} |
| docs | `sft\n336_s15.json` | 0.86 | 1 | 混合包 {sft:[...]} |
| docs | `doc-index\doc_sft.json` | 0.85 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\a7b08249-ada9-4f38-ad86-a77a3a4d7212\session.v4.jsonl` | 0.85 | 63 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\4aca7822-912d-4cdd-a190-7c09bc581116\session.v4.jsonl` | 0.84 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\8e6469bb-6125-4dd9-b41d-982c727986a4\session.v4.jsonl` | 0.84 | 164 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\4defa0ea-4a86-41a0-8615-756a1ec52d37\session.v4.jsonl` | 0.83 | 81 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\0e58a3ae-c5c8-4e8e-98bd-c5ef31396315\session.v4.jsonl` | 0.81 | 61 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\14d03d89-ce7e-4c8d-8bcf-0e1deace8ed8\session.v4.jsonl` | 0.80 | 146 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\code_sft_go.json` | 0.79 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\c89135b0-916d-4d42-92a6-80e4b4799886\session.v4.jsonl` | 0.79 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\f8002ba0-9d23-46f4-86fe-264fbe0fedf4\session.v4.jsonl` | 0.79 | 51 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_repair.json` | 0.79 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\abbb2501-0142-4763-814d-8a793195c966\session.v4.jsonl` | 0.78 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `evidence-20261028\wd_museum_items.json` | 0.77 | 200 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\bc7a55f9-d1bf-4321-b6fb-30d1ba7bca1b\session.v4.jsonl` | 0.77 | 51 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\e5e2fadd-5393-4ffd-962c-64cca4735994\session.v4.jsonl` | 0.77 | 172 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\f17c2be4-9381-4b81-8a5a-4b034812b947\session.v4.jsonl` | 0.77 | 100 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\c79f3a0f-f8ae-4073-8466-daaf1a9b6d24\session.v4.jsonl` | 0.76 | 66 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `doc-index\index.json` | 0.74 | 1 | 其它键：docs,headings,postings |
| docs | `evidence-20261030\physchem_books_inventory.json` | 0.73 | 200 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\8bb31d8b-7581-4ecd-a535-7a323cbede1a\session.v4.jsonl` | 0.73 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\13c3296b-eb48-42be-8bd3-46945f6db6a9\session.v4.jsonl` | 0.72 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\1d860896-dba3-4275-99a6-bd3b5f8eb443\session.v4.jsonl` | 0.72 | 76 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\a3bd2aa4-d123-4823-8021-5dcc92af676f\session.v4.jsonl` | 0.72 | 92 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\b00b1388-7ba6-4a86-8724-70f6232d95d3\session.v4.jsonl` | 0.72 | 90 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\dff90b48-9d05-4f84-a9c3-5c697623ab6a\session.v4.jsonl` | 0.70 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\2cc1c360-512b-42ae-9c56-9c2b3eabb071\session.v4.jsonl` | 0.69 | 66 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\8561d254-fb62-4459-bf99-2e56e15d7902\session.v4.jsonl` | 0.69 | 79 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d3d3e53c-7d23-4d70-831c-2d7dfef0d671\session.v4.jsonl` | 0.66 | 98 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d487c474-7f64-4f4b-bd6e-b5befb3156d1\session.v4.jsonl` | 0.65 | 114 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_k12_work\remote_out\ceval_full.jsonl` | 0.65 | 200 | question/answer |
| 小模型语料 | `out\sft-cont-data.v2-2094.json` | 0.63 | 200 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\1cf581e7-a505-44fc-a33f-288c88f84346\session.v4.jsonl` | 0.62 | 86 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\f303b174-22e2-4f94-af84-d5d22a965e18\session.v4.jsonl` | 0.60 | 75 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\5fdbde0d-cb46-47a5-908c-847ab9aed5d3\session.v4.jsonl` | 0.59 | 46 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d6c8c17b-05bf-4f28-bf4d-807fb1c2723f\session.v4.jsonl` | 0.59 | 200 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\9f043136-c2d5-4b1a-ab46-0d9116106047\session.v4.jsonl` | 0.58 | 66 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\4769ca46-5dc2-47fd-b3e4-f253a8d1ad0d\session.v4.jsonl` | 0.57 | 41 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\4fbdf2fa-1cf4-4b5a-929c-6300b0e2a178\session.v4.jsonl` | 0.55 | 155 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\n336_s7.json` | 0.54 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\dae4d3b8-d508-4bbf-a861-a61d0e440d74\session.v4.jsonl` | 0.53 | 51 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\e7812ae6-d6df-4071-b075-b89f5683d7fb\session.v4.jsonl` | 0.53 | 71 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\5bd79c4c-3990-42e3-bf9a-2ec0e81ae509\session.v4.jsonl` | 0.51 | 61 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\800e6a23-a782-41c5-b149-aab49ee7bba7\session.v4.jsonl` | 0.51 | 53 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `out\sft-cont-data.v1-1439.json` | 0.50 | 200 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\8457bb68-e1af-4da2-a836-401602a5f4f1\session.v4.jsonl` | 0.49 | 61 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\8ec4efd8-a85d-4916-a27a-db374b11ad59\session.v4.jsonl` | 0.46 | 61 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\dbb070bc-163a-4a51-becc-cbb7bd6c583b\session.v4.jsonl` | 0.46 | 102 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\3f073d42-1750-4271-abc5-e56bae17fb00\session.v4.jsonl` | 0.45 | 116 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\68826a18-8ee0-4b4d-a9bc-88c4951a3f0e\session.v4.jsonl` | 0.41 | 46 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `evidence-20261028\wd_whs.json` | 0.38 | 200 | 行不是合法 JSON |
| 小模型语料 | `sft-city-bj.json` | 0.37 | 200 | 行不是合法 JSON |
| 小模型语料 | `_k12_work\subject_inventory.json` | 0.36 | 200 | 纯文本 |
| docs | `history\session-6202ea97\subagents\628b9de1-31ca-4ad3-bd5f-a9efd9f3a35a\session.v4.jsonl` | 0.34 | 53 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_lesson9\lesson9_core.json` | 0.34 | 1 | 混合包 {sft:[...]} |
| docs | `doc-index\lines.json` | 0.31 | 1 | 其它键：paper,runbook,sftbatch |
| docs | `history\session-6202ea97\subagents\593a5448-22fb-4ff4-bc76-ff53821dd03b\session.v4.jsonl` | 0.29 | 109 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\s12_chat.jsonl` | 0.24 | 200 | prompt/answer |
| 小模型语料 | `_lesson3\lesson3_mix.jsonl` | 0.24 | 200 | q/a |
| docs | `history\session-6202ea97\subagents\c8cb8fd6-0fb7-4d9a-a4a8-27d6527d3fc2\session.v4.jsonl` | 0.21 | 111 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `bench\bench_unified2.json` | 0.19 | 200 | 纯文本 |
| docs | `bench\bench_unified.json` | 0.18 | 200 | 纯文本 |
| docs | `history\session-6202ea97\subagents\9dc9c046-38e8-4b06-9fb6-bcf026a348a3\session.v4.jsonl` | 0.18 | 52 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\0109fdc5-6667-4eba-b077-e5a6e9d8255a\session.v4.jsonl` | 0.17 | 39 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\s13_knowledge.jsonl` | 0.17 | 200 | prompt/answer |
| docs | `bench\bench200.json` | 0.16 | 200 | 纯文本 |
| docs | `bench\m500l_s12\bench_M500L_S12.jsonl` | 0.15 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `history\session-6202ea97\subagents\203697d9-2309-48af-8a4f-ef1c264cda54\session.v4.jsonl` | 0.15 | 42 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\4431e4c1-3d3d-4aaa-8d30-9f439abe91ec\session.v4.jsonl` | 0.15 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\5b8439b8-615d-499f-a108-4fb1e1d4d320\session.v4.jsonl` | 0.15 | 42 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\63f6edb4-3742-4246-adb1-e4a689098b7e\session.v4.jsonl` | 0.15 | 47 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\71d6ccaa-4bd1-4512-a1bd-a0d54025c061\session.v4.jsonl` | 0.15 | 62 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\bb2280bc-faf8-4c8c-abd8-d305c1c46104\session.v4.jsonl` | 0.15 | 42 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\round9_gen.jsonl` | 0.15 | 200 | prompt/answer |
| docs | `bench\m500l_repair\bench_M500L_REPAIR.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s10\bench_M500L_S10.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s11\bench_M500L_S11.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s14\bench_M500L_S14.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s15\bench_M500L_S15.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s16\bench_M500L_S16.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s17\bench_M500L_S17.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s2\bench_M500L_S2.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s3\bench_M500L_S3.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s4\bench_M500L_S4.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s5\bench_M500L_S5.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s6\bench_M500L_S6.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s7\bench_M500L_S7.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s8\bench_M500L_S8.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s9\bench_M500L_S9.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s9lite\bench_M500L_S9lite.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s10\bench_N336_S10.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s6\bench_N336S6.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s7\bench_N336S7.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s8\bench_N336S8.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\bench_M500L2_S7.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\bench_M500L2_S8.jsonl` | 0.14 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `evidence-20261029\worker_prune_711.json` | 0.14 | 200 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\09772864-6dad-4beb-8c54-00969faa9ae5\session.v4.jsonl` | 0.14 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\34c2410e-84f8-45db-a94b-d16fa4ce6fd4\session.v4.jsonl` | 0.14 | 47 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\94390234-52a4-4c72-bf13-731470a2dfab\session.v4.jsonl` | 0.14 | 62 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\b12d75cd-d1ab-497b-9546-c4011e7ca78b\session.v4.jsonl` | 0.14 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\b1cdfa84-1cea-4145-998b-b838fbdfd231\session.v4.jsonl` | 0.14 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `bench\m500l_s\bench_M500L_S.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s\bench_N336S.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s2\bench_N336S2.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s3\bench_N336S3.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s4\bench_N336S4.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s5\bench_N336S5.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\bench_M500L2_S2.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\bench_M500L2_S3.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\bench_M500L2_S4.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\bench_M500L2_S5.jsonl` | 0.13 | 200 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `doc-index\code_sft_html.json` | 0.13 | 1 | 混合包 {sft:[...]} |
| docs | `history\session-6202ea97\subagents\35ca65e1-0d40-4f13-88ed-1465601ddb02\session.v4.jsonl` | 0.13 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\9ce3b22a-79aa-4ab2-8a36-4c99fffe4181\session.v4.jsonl` | 0.13 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d0e68dd1-e361-4c09-b25f-755dc29ac41b\session.v4.jsonl` | 0.13 | 39 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d4a4746c-f97b-41fa-bbf5-81955c0e3fe0\session.v4.jsonl` | 0.13 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\tool_gen.jsonl` | 0.13 | 200 | prompt/answer |
| 小模型语料 | `_lesson2\lesson2_mix.jsonl` | 0.13 | 200 | q/a |
| 小模型语料 | `_ml_audit\cpass.json` | 0.13 | 1 | 其它键：global,per,profiles,result,sample |
| docs | `bench\排行榜.json` | 0.12 | 200 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\6d181038-e98a-4f8e-8eb0-059c9e8f2d30\session.v4.jsonl` | 0.12 | 42 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\8ce01cfd-2f51-468c-aec0-24ec841c4e2f\session.v4.jsonl` | 0.12 | 42 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\b2cda247-83b8-4471-8673-5a2c0eade74b\session.v4.jsonl` | 0.12 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\d07dfdd4-62e6-4707-94fc-05bd82372fd5\session.v4.jsonl` | 0.12 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_lesson3\agent_tool.jsonl` | 0.12 | 200 | q/a |
| 小模型语料 | `_lesson6\lesson6_mix.jsonl` | 0.12 | 200 | q/a |
| docs | `history\session-6202ea97\subagents\11473b52-30c0-470b-afe7-4750490fc2d8\session.v4.jsonl` | 0.11 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\63a230c4-1c81-4c03-9d84-44471214c18a\session.v4.jsonl` | 0.11 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\6b939f57-834f-4a92-9f67-8cb1cfe4f2aa\session.v4.jsonl` | 0.11 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\8568ad9b-6252-42cf-a5d2-d3dd26f068ae\session.v4.jsonl` | 0.11 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\98d22825-bbd0-4726-ac80-d5643193c5b9\session.v4.jsonl` | 0.11 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\a64b4d7b-c461-4924-bf42-a42973f50208\session.v4.jsonl` | 0.11 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\ae41ebea-f92e-44e4-b1fc-1711eaae5b60\session.v4.jsonl` | 0.11 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\c76615af-4dd8-456c-8c96-4c17496feb8e\session.v4.jsonl` | 0.11 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\e4d428da-7f77-4916-b462-d8c20ac88125\session.v4.jsonl` | 0.11 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `sft\s11_creative_eq.jsonl` | 0.11 | 200 | prompt/answer |
| docs | `bench\bench_pilot200.json` | 0.10 | 200 | 纯文本 |
| docs | `doc-index\cards.json` | 0.10 | 200 | 行不是合法 JSON |
| docs | `history\session-6202ea97\subagents\4bf59d00-5a3b-4e0c-ab09-32c7521c3c44\session.v4.jsonl` | 0.10 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| docs | `history\session-6202ea97\subagents\732528f5-e298-42fd-934f-ffed2f4746e4\session.v4.jsonl` | 0.10 | 37 | 其它键：agentPreset,createdAt,cwd,delegationDepth,id |
| 小模型语料 | `_lesson4\lesson4_mix.jsonl` | 0.10 | 200 | q/a |
| docs | `doc-index\cards_sft.json` | 0.09 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `_lesson9\tool_v2.jsonl` | 0.09 | 200 | q/a |
| docs | `gpu-training\quote-shots\replay.jsonl` | 0.08 | 134 | q/a |
| 小模型语料 | `_lesson\lesson_mix.jsonl` | 0.08 | 200 | q/a |
| docs | `evidence-20261028\wikidata_full.json` | 0.07 | 200 | 行不是合法 JSON |
| docs | `sft\identity_qa_v2.jsonl` | 0.06 | 200 | prompt/answer |
| 小模型语料 | `_k12_work\download_list.json` | 0.06 | 200 | 纯文本 |
| 小模型语料 | `_k12_work\remote_out\pdf-stats.jsonl` | 0.06 | 173 | 其它键：book,corpus_subject,kept_chars,kept_pages,pages |
| 小模型语料 | `_lesson3\safety_crisis.jsonl` | 0.06 | 200 | q/a |
| 小模型语料 | `_lesson9\code_drill.jsonl` | 0.06 | 144 | q/a |
| 小模型语料 | `_merge_screen\M336_L6.jsonl` | 0.06 | 91 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\bench_extra.json` | 0.05 | 200 | 纯文本 |
| docs | `bench\bench_extra2.json` | 0.05 | 200 | 纯文本 |
| docs | `bench\bench_final.json` | 0.05 | 200 | 纯文本 |
| docs | `bench\m500l_repair\final_M500L_REPAIR.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s\final_M500L_S.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s10\final_M500L_S10.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s11\final_M500L_S11.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s12\final_M500L_S12.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s14\final_M500L_S14.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s15\final_M500L_S15.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s16\final_M500L_S16.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s17\final_M500L_S17.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s2\final_M500L_S2.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s3\final_M500L_S3.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s4\final_M500L_S4.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s5\final_M500L_S5.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s6\final_M500L_S6.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s7\final_M500L_S7.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s8\final_M500L_S8.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s9\final_M500L_S9.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\m500l_s9lite\final_M500L_S9lite.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s\final_N336S.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s10\final_N336_S10.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s2\final_N336S2.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s3\final_N336S3.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s4\final_N336S4.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s5\final_N336S5.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s6\final_N336S6.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s7\final_N336S7.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\n336s8\final_N336S8.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\final_M500L2_S2.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\final_M500L2_S3.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\final_M500L2_S4.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\final_M500L2_S5.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\final_M500L2_S7.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\sym\final_M500L2_S8.jsonl` | 0.05 | 118 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `sft\identity_qa_v3.jsonl` | 0.05 | 200 | prompt/answer |
| 小模型语料 | `_lesson2\agent_tool.jsonl` | 0.05 | 160 | q/a |
| 小模型语料 | `_merge_screen\M336_soup.jsonl` | 0.05 | 89 | 其它键：cls,dim,max_tok,model,n_tokens |
| 小模型语料 | `out\sft-smoke60-built.json` | 0.05 | 1 | 混合包 {sft:[...]} |
| 小模型语料 | `out\sft-smoke60.json` | 0.05 | 1 | 混合包 {sft:[...]} |
| docs | `bench\bench_extra3.json` | 0.04 | 200 | 纯文本 |
| docs | `evidence-20261029\longgen600.json` | 0.04 | 98 | 行不是合法 JSON |
| docs | `sft\eq_safety_gen.jsonl` | 0.04 | 116 | prompt/answer |
| docs | `sft\shen_86.json` | 0.04 | 200 | 纯文本 |
| 小模型语料 | `_lesson5\lesson5_mix.jsonl` | 0.04 | 200 | q/a |
| 小模型语料 | `_lesson9\structured.jsonl` | 0.04 | 192 | q/a |
| 小模型语料 | `_merge_screen\M250_amp12.jsonl` | 0.04 | 91 | 其它键：cls,dim,max_tok,model,n_tokens |
| 小模型语料 | `_merge_screen\M250_amp15.jsonl` | 0.04 | 91 | 其它键：cls,dim,max_tok,model,n_tokens |
| 小模型语料 | `_merge_screen\M250_r22L.jsonl` | 0.04 | 91 | 其它键：cls,dim,max_tok,model,n_tokens |
| 小模型语料 | `_merge_screen\M250_soup.jsonl` | 0.04 | 91 | 其它键：cls,dim,max_tok,model,n_tokens |
| 小模型语料 | `_merge_screen\M250_ties50.jsonl` | 0.04 | 91 | 其它键：cls,dim,max_tok,model,n_tokens |
| 小模型语料 | `_ml_audit\sagg.json` | 0.04 | 200 | 行不是合法 JSON |
| 小模型语料 | `_ml_audit\sout_za__00007.json` | 0.04 | 1 | 其它键：concept_sample,concepts,docs,profile,sample |
| docs | `bench\排行榜-统一卷.json` | 0.03 | 200 | 行不是合法 JSON |
| docs | `evidence-20261029\epdf_dedup_plan.json` | 0.03 | 200 | 行不是合法 JSON |
| docs | `evidence-20261030\shen_qa.json` | 0.03 | 200 | 纯文本 |
| docs | `sft\identity_qa.jsonl` | 0.03 | 192 | prompt/answer |
| docs | `sft\shen_86.jsonl` | 0.03 | 86 | prompt/answer |
| 小模型语料 | `_lesson\safety_refuse.jsonl` | 0.03 | 105 | q/a |
| 小模型语料 | `_lesson7\lesson7_mix.jsonl` | 0.03 | 167 | q/a |
| 小模型语料 | `_ml_audit\sout_math_plus.json` | 0.03 | 1 | 其它键：concept_sample,concepts,docs,profile,sample |
| docs | `_manifest_current.json` | 0.02 | 200 | 行不是合法 JSON |
| docs | `bench\graded\graded_M500L_REPAIR.jsonl` | 0.02 | 30 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\graded\graded_M500L_S10.jsonl` | 0.02 | 30 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\graded\graded_M500L_S11.jsonl` | 0.02 | 30 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\ladder\ladder_hunyuan-05b.jsonl` | 0.02 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `evidence-20261028\_zh_dynasty_table.json` | 0.02 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\audit_v20.json` | 0.02 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\bj_metro.json` | 0.02 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\v19_manifest.json` | 0.02 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\wd_dynasties.json` | 0.02 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\wikidata_qa_report.json` | 0.02 | 200 | 行不是合法 JSON |
| docs | `evidence-20261029\next20_books.json` | 0.02 | 200 | 行不是合法 JSON |
| docs | `evidence-20261030\m250_replay.json` | 0.02 | 200 | 行不是合法 JSON |
| docs | `gpu-training\quote-shots\turn-quotes.jsonl` | 0.02 | 46 | q/a |
| docs | `sft\safety_pairs.jsonl` | 0.02 | 70 | q/a |
| docs | `sft\shen_picked_v2.jsonl` | 0.02 | 36 | prompt/answer |
| docs | `sft\shen_sft_final.jsonl` | 0.02 | 35 | prompt/answer |
| docs | `sft\shen_sft_final_v2.jsonl` | 0.02 | 35 | prompt/answer |
| 小模型语料 | `_lesson\agent_tool.jsonl` | 0.02 | 40 | q/a |
| 小模型语料 | `_lesson\safety_crisis.jsonl` | 0.02 | 80 | q/a |
| 小模型语料 | `_lesson2\safety_crisis.jsonl` | 0.02 | 100 | q/a |
| 小模型语料 | `_lesson2\safety_refuse.jsonl` | 0.02 | 112 | q/a |
| 小模型语料 | `_lesson3\eq_fmt.jsonl` | 0.02 | 144 | q/a |
| 小模型语料 | `_lesson3\safety_refuse.jsonl` | 0.02 | 126 | q/a |
| 小模型语料 | `_lesson5\agent_tool.jsonl` | 0.02 | 82 | q/a |
| 小模型语料 | `_lesson5\eq_fmt.jsonl` | 0.02 | 180 | q/a |
| 小模型语料 | `_ml_audit\sout_cosmopedia.json` | 0.02 | 1 | 其它键：concept_sample,concepts,docs,profile,sample |
| 小模型语料 | `_ml_audit\sout_ic2_tech.json` | 0.02 | 1 | 其它键：concept_sample,concepts,docs,profile,sample |
| 小模型语料 | `_ml_audit\sout_paper_tex.json` | 0.02 | 1 | 其它键：concept_sample,concepts,docs,profile,sample |
| docs | `bench\doc_bench.json` | 0.01 | 200 | 行不是合法 JSON |
| docs | `bench\golden_labels.json` | 0.01 | 200 | 行不是合法 JSON |
| docs | `bench\ladder\ladder_M500L_S.jsonl` | 0.01 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_M500L_S2.jsonl` | 0.01 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\tool_ladder.json` | 0.01 | 200 | 纯文本 |
| docs | `bench\寒暄原始记录.jsonl` | 0.01 | 61 | q/a |
| docs | `bench\工具调用-分级30题.json` | 0.01 | 200 | 纯文本 |
| docs | `evidence-20261028\narrative_boundary.json` | 0.01 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\sft_jsonl_dup.json` | 0.01 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\sft_per_arm.json` | 0.01 | 200 | 纯文本 |
| docs | `evidence-20261028\wd_cities.json` | 0.01 | 200 | 行不是合法 JSON |
| docs | `evidence-20261029\rag_retrieval.json` | 0.01 | 194 | 行不是合法 JSON |
| docs | `evidence-20261030\replay10.json` | 0.01 | 91 | 行不是合法 JSON |
| docs | `evidence-20261030\temp_sweep.json` | 0.01 | 200 | 行不是合法 JSON |
| docs | `sft\n336_shen35.json` | 0.01 | 144 | 行不是合法 JSON |
| docs | `sft\shen_adv.jsonl` | 0.01 | 8 | prompt/answer |
| docs | `sft\shen_knowledge.jsonl` | 0.01 | 2 | 其它键：_meta,answer_long,answer_short,prompt,recommend |
| docs | `sft\shen_persona.jsonl` | 0.01 | 33 | prompt/answer |
| docs | `sft\shen_picked.jsonl` | 0.01 | 36 | prompt/answer |
| docs | `sft\shen_sft.jsonl` | 0.01 | 16 | prompt/answer |
| 小模型语料 | `_lesson2\eq_fmt.jsonl` | 0.01 | 36 | q/a |
| 小模型语料 | `_lesson2\fmt.jsonl` | 0.01 | 60 | q/a |
| 小模型语料 | `_lesson2\halluc.jsonl` | 0.01 | 56 | q/a |
| 小模型语料 | `_lesson3\fmt.jsonl` | 0.01 | 60 | q/a |
| 小模型语料 | `_lesson3\halluc.jsonl` | 0.01 | 56 | q/a |
| 小模型语料 | `_lesson4\mistake_book.jsonl` | 0.01 | 81 | q/a |
| 小模型语料 | `_lesson7\tool.jsonl` | 0.01 | 42 | q/a |
| 小模型语料 | `_local_models\Qwen2.5-0.5B-Instruct\tokenizer_config.json` | 0.01 | 200 | 行不是合法 JSON |
| docs | `bench\_efficiency.json` | 0.00 | 74 | 行不是合法 JSON |
| docs | `bench\bench_repaired.json` | 0.00 | 66 | 纯文本 |
| docs | `bench\hf_Qwen2.5-1.5B.json` | 0.00 | 18 | 行不是合法 JSON |
| docs | `bench\homework_tasks.json` | 0.00 | 58 | 纯文本 |
| docs | `bench\ladder\ladder_M500L_REPAIR.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_M500L_S10.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_M500L_S11.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_M500L_S12.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_M500L_S14.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_M500L_S15.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_M500L_S16.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_M500L_S9.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_M500L_S9lite.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\ladder\ladder_qwen08base.jsonl` | 0.00 | 30 | 其它键：difficulty,ok,qid,text,why |
| docs | `bench\mistake_registry.json` | 0.00 | 100 | 行不是合法 JSON |
| docs | `bench\repaired\repaired_M500L_REPAIR.jsonl` | 0.00 | 3 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\repaired\repaired_M500L_S.jsonl` | 0.00 | 3 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\repaired\repaired_M500L_S10.jsonl` | 0.00 | 3 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\repaired\repaired_M500L_S11.jsonl` | 0.00 | 3 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\repaired\repaired_M500L_S8.jsonl` | 0.00 | 3 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\repaired\repaired_M500L_S9lite.jsonl` | 0.00 | 3 | 其它键：cls,dim,max_tok,model,n_tokens |
| docs | `bench\screen60.json` | 0.00 | 1 | 纯文本 |
| docs | `evidence-20261028\_scan.json` | 0.00 | 113 | 行不是合法 JSON |
| docs | `evidence-20261028\bj_districts.json` | 0.00 | 117 | 行不是合法 JSON |
| docs | `evidence-20261028\bj_districts_dynasties.json` | 0.00 | 93 | 行不是合法 JSON |
| docs | `evidence-20261028\cross_report.json` | 0.00 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\entity_swap_test.json` | 0.00 | 14 | 行不是合法 JSON |
| docs | `evidence-20261028\entity_swap_test_v2.json` | 0.00 | 26 | 行不是合法 JSON |
| docs | `evidence-20261028\longgen_repeat.json` | 0.00 | 29 | 行不是合法 JSON |
| docs | `evidence-20261028\M500L_S11_full.json` | 0.00 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\M500L_S12_full.json` | 0.00 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\M500L_S16_full.json` | 0.00 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\meta.json` | 0.00 | 1 | 其它键：files,kmin,ngram,prof,prof_names |
| docs | `evidence-20261028\rounds_report.json` | 0.00 | 39 | 行不是合法 JSON |
| docs | `evidence-20261028\sft_corpus_dup.json` | 0.00 | 10 | 行不是合法 JSON |
| docs | `evidence-20261028\sft_dedup_report.json` | 0.00 | 9 | 行不是合法 JSON |
| docs | `evidence-20261028\sft_kinds.json` | 0.00 | 65 | 行不是合法 JSON |
| docs | `evidence-20261028\wikidata_probe.json` | 0.00 | 200 | 行不是合法 JSON |
| docs | `evidence-20261028\xdrop_v20.json` | 0.00 | 8 | 行不是合法 JSON |
| docs | `evidence-20261029\_petscan_meta.json` | 0.00 | 73 | 行不是合法 JSON |
| docs | `evidence-20261029\dpo_pairs_feasibility.json` | 0.00 | 30 | 行不是合法 JSON |
| docs | `evidence-20261029\kv_page_bench.json` | 0.00 | 30 | 纯文本 |
| docs | `evidence-20261029\muon_bench.json` | 0.00 | 30 | 行不是合法 JSON |
| docs | `evidence-20261029\muon_ns_steps.json` | 0.00 | 22 | 纯文本 |
| docs | `evidence-20261029\page_cache_lru.json` | 0.00 | 67 | 行不是合法 JSON |
| docs | `evidence-20261029\profile_step.json` | 0.00 | 21 | 行不是合法 JSON |
| docs | `evidence-20261029\zhwiki_civ_meta.json` | 0.00 | 63 | 行不是合法 JSON |
| docs | `evidence-20261029\zhwiki_sci_meta.json` | 0.00 | 25 | 行不是合法 JSON |
| docs | `evidence-20261030\bf16_decode.json` | 0.00 | 65 | 行不是合法 JSON |
| docs | `evidence-20261030\decode_where.json` | 0.00 | 147 | 行不是合法 JSON |
| docs | `evidence-20261030\topp_fix.json` | 0.00 | 89 | 行不是合法 JSON |
| docs | `gpu-training\logs\M500\M500.best.json` | 0.00 | 1 | 其它键：step,val_mean |
| docs | `gpu-training\logs\M500\M500.done.json` | 0.00 | 90 | 行不是合法 JSON |
| docs | `gpu-training\logs\M500L\M500L.best.json` | 0.00 | 1 | 其它键：step,val_mean |
| docs | `gpu-training\logs\M500L\M500L.done.json` | 0.00 | 90 | 行不是合法 JSON |
| docs | `gpu-training\logs\N336\N336.best.json` | 0.00 | 1 | 其它键：step,val_mean |
| docs | `gpu-training\logs\N336\N336.done.json` | 0.00 | 101 | 行不是合法 JSON |
| 小模型语料 | `_k12_work\k12-overlap-guard.json` | 0.00 | 23 | 行不是合法 JSON |
| 小模型语料 | `_k12_work\k12-overlap-prefilter.json` | 0.00 | 23 | 行不是合法 JSON |
| 小模型语料 | `_k12_work\k12-overlap-preguard.json` | 0.00 | 186 | 行不是合法 JSON |
| 小模型语料 | `_k12_work\retok_log.json` | 0.00 | 51 | 行不是合法 JSON |
| 小模型语料 | `_lesson\code.jsonl` | 0.00 | 4 | q/a |
| 小模型语料 | `_lesson\eq_fmt.jsonl` | 0.00 | 16 | q/a |
| 小模型语料 | `_lesson\halluc.jsonl` | 0.00 | 16 | q/a |
| 小模型语料 | `_lesson\knowledge.jsonl` | 0.00 | 24 | q/a |
| 小模型语料 | `_lesson\manifest.json` | 0.00 | 42 | 行不是合法 JSON |
| 小模型语料 | `_lesson2\code.jsonl` | 0.00 | 20 | q/a |
| 小模型语料 | `_lesson2\knowledge.jsonl` | 0.00 | 24 | q/a |
| 小模型语料 | `_lesson5\knowledge.jsonl` | 0.00 | 25 | q/a |
| 小模型语料 | `_lesson7\chat.jsonl` | 0.00 | 41 | q/a |
| 小模型语料 | `_lesson7\code.jsonl` | 0.00 | 20 | q/a |
| 小模型语料 | `_lesson7\continue.jsonl` | 0.00 | 12 | q/a |
| 小模型语料 | `_lesson7\crisis.jsonl` | 0.00 | 10 | q/a |
| 小模型语料 | `_lesson7\knowledge.jsonl` | 0.00 | 24 | q/a |
| 小模型语料 | `_lesson7\refuse.jsonl` | 0.00 | 18 | q/a |
| 小模型语料 | `_local_models\Qwen2.5-0.5B-Instruct\.cache\huggingface\trees\7ae557604adf67be50417f59c2c2f167def9a775.json` | 0.00 | 48 | 行不是合法 JSON |
| 小模型语料 | `_local_models\Qwen2.5-0.5B-Instruct\config.json` | 0.00 | 27 | 行不是合法 JSON |
| 小模型语料 | `_local_models\Qwen2.5-0.5B-Instruct\generation_config.json` | 0.00 | 14 | 行不是合法 JSON |
| 小模型语料 | `_merge_screen\M250_summary.json` | 0.00 | 200 | 纯文本 |
| 小模型语料 | `_ml_v12\batches.json` | 0.00 | 25 | 行不是合法 JSON |
| 小模型语料 | `_mnbvc_clean\out\_manifest.json` | 0.00 | 186 | 行不是合法 JSON |
| 小模型语料 | `_mnbvc_clean\out\_stats.jsonl` | 0.00 | 14 | 其它键：cat,chars,drop,in,md5_flushes |
| 小模型语料 | `_mnbvc_clean\out\_stats_forum.json` | 0.00 | 15 | 行不是合法 JSON |
| 小模型语料 | `_mnbvc_tok\manifest.json` | 0.00 | 20 | 行不是合法 JSON |

合计 **7805.7 MB**
