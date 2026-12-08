# v8i6–v8i10 语料增补记录（2026-12-08）

同一次 CPT 运行（002，45.825B token 预算）内，按存盘点热切换语料版本，每次 0 步损失。

| 版本 | 切换时间/step | 主要变化 | 关键占比 |
|---|---|---|---|
| v8i5b | 12/08 01:12 / step 194,000 | new_behavior 近重复去重（−9%） | — |
| v8i6 | 09:58 / step 197,500 | **new_encyclopedia 扩到 2.72B**（+zhwiki_clean 1.65B + books_zh2 0.24B），权重 1.10B | 百科 8.1% |
| v8i7 | 10:36 / step 197,750 | + math_zh 96M、reason_zh 63M、dialogue_zh 31M | 百科 8.1%、数学 1.8%、推理 1.5%、对话 1.1% |
| v8i8 | 11:15 / step 198,000 | 均权给百科；对话去重（−25.6%）；+story_zh | 百科 9.9%、数学 1.1%、推理 0.8%、对话 0.6% |
| v8i10 | 13:13 / step 198,750 | +law 38.8M、oss 16.6M、edu 56M、tech 38.4M、bio 0.73M、api_know 2.9M、story、letter | 百科 9.9%、law 1.3%、edu 1.4%、tech 1.0%、oss 0.6%、bio 0.2%、api 0.3% |

## 数据来源
- **百科/教材**：`zhwiki_clean`（1.65B token）+ `corpus-v23/books_zh2_packed`（0.24B）
- **数学**：HF `TICK666/Basic-Math-Chinese-1M-V1.1`（121MB）+ `ALmonster/MathInstruct-Chinese`（256k 条）
- **推理**：HF `Mxode/Chinese-OpenQA-Reasoning-50K`（prompt+reasoning+content）
- **对话/情感**：HF `svjack/GLM-Open-Dialogue-Chinese`（123MB，去重 25.6%）
- **法规/制度**：002 `sft_law_qa.jsonl`（19.5 万条）+ `xiangyu_oss_pack`（7.35 万条 OSS 规则）
- **教育**：002 `v8i_new_k12_final` + `v8i3_k12_textbook` 合并（56M token）
- **技术文档**：`F:\技术笔记\xuetangx\docs` 60 篇改造 + 002 `_books_clean`（中文计算机书）→ 38.4M token
- **生物/医学**：`E:\backup_api_gen\biology.jsonl` 2.5k + 新生成 5k 条
- **API 知识**：DeepSeek 生成 6 万条（百科/哲学/心理/历史/地理/科技/常识/基金股票），与 27 万条旧 prompt 去重
- **故事/信件**：60 篇长故事（3–4 章）+ 20 篇短篇 + 4,002 条小故事/信件

## 生成/清洗脚本
- `ops/corpus/_clean_v8i5_fast.py`、`_clean_v8i5b.py`、`_build_v8i5.py`、`_bucket_stats.py`
- `ops/sft/_gen_api_extra.py`（60k 知识）、`_gen_story_letter.py`、`_gen_story60.py`、`_gen_story20.py`、`_gen_bio.py`
- `ops/corpus/_tokenize_hf_extra.py`

## K12 200 题评测（2026-12-08，019，3 个自研臂）

| 臂 | 得分 |
|---|---:|
| 295 | 49/199 (24.6%) |
| t2r | 51/199 (25.6%) |
| t2rb | **52/199 (26.1%)** |

科目：物理 45–50% 最好，人文地理/道德与法治 10% 最差。三臂几乎一致 → 反映 SFT 前知识水位。评测集：`.cache/eval_k12_200.jsonl`，脚本 `ops/bench/_eval_k12_200.py`。
