# cpt_new/cwt — CWT2.0-HQ 中文网页 新料 审计+去重+清洗 — 2026-12-21

> 机器：002（112 核 / 1 TB 内存，磁盘 127G 起）。
> 源（只读）：`/root/autodl-tmp/new_src/cwt2hq/part-*.parquet`（`Morton-Li/ChineseWebText2.0-HighQuality` = CASIA-LM ChineseWebText2.0 partial，hf-mirror 下载）。
> 输出：`/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/cwt/`（4 shards + manifest + stats + QA）。
> tokenizer：`/root/autodl-tmp/tokenizer65k/tokenizer.json`（vocab 65,536，EOS=1，uint16）。**不训练、不 commit。**
> 用户调整：CWT 保留为新料但**不超过 0.3–0.5B clean**，优先保证英文新料。本报告为 CWT 交付；英文另见 `docs/data/cpt-new-english-20261221.md`。

## 0. 一句话结论

下载并处理 **19 个 parquet（2.41 GB / 1,900,000 篇 / 773,817,777 raw token）**。规则清洗后 **482,648,714 token（1,311,895 篇）**；与旧料 token 哈希去重后 **新增保留 249,895,892 token / 615,495 docs（0.250B，4 shards，499.8 MB）**，全部 EOS/大小/空文档校验 PASS，抽检 20 篇 0 规则命中。
**关键发现：CWT2.0-HQ 与 fixed2 的 `new_zh`（4.5B，10,464,370 篇）高度重合**——清洗后语料中 **695,358 篇（53.0% 篇）/ 232,327,249 token（48.1%）** 的全文或 128-prefix 哈希命中 `fixed2/new_zh`，且 **全部** overlap 都来自 `new_zh`（`V17 mix` 0、`old used` 0）。即 CWT2.0-HQ 就是 fixed2 `new_zh`（v8i2_zh_clean__new_zh_ladder）的上游源，**真正的新增只有 0.250B token**——低于 0.3–0.5B 目标区间下限（未超上限 0.5B）。若需补到 0.3–0.4B，需再下载/清洗约 4–6 个 parquet（未做，见 §8）。

## 1. 交付物

```
002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/cwt/
├── manifest.json / manifest.cwt.json      (1990 B)
├── _cwt_stats.json                        (pass1+pass2+规则)
├── _cwt_qa20.json                         (独立校验 + 20 条抽检)
├── cwt2hq-000.bin   80,000,707 tok / 195,052 docs   (160,001,414 B)
├── cwt2hq-001.bin   80,000,355 tok / 194,626 docs   (160,000,710 B)
├── cwt2hq-002.bin   80,000,497 tok / 201,656 docs   (160,000,994 B)
└── cwt2hq-003.bin    9,894,333 tok /  24,161 docs   ( 19,788,666 B)
```
- **合计 249,895,892 token（含 EOS）/ 615,495 docs / 249,280,397 content token / 499,791,784 B（≈476.6 MiB）**。
- token 口径：`tokens`=uint16 个数（含每篇 EOS=1）；`content_tokens=tokens−docs`。
- 构建/索引：`002:/root/autodl-tmp/corpus-knowledge-cpt/_cwt_build/`（`cwt_rules.py`、`cwt_pass1.py`、`cwt_pass2.py`、`cwt_old_index.py`、`cwt_manifest_qa.py`、`cwt_overlap_prof.py`、`_unseen_build` 索引、`old_index/`、`pass1/`）；本地缓存 `.cache/cwt/`。
- 源文件：`/root/autodl-tmp/new_src/cwt2hq/`：`part-000000..000013`（14 个）+ `part-000041..000045`（5 个）= **19 个文件，2,413,334,932 B**；hf-mirror 顺序下载（`CASIA-LM_ChineseWebText2.0_partial-0000NN.parquet`），原计划 1..40 与 41..80 两路并行，拿到 19 个完整文件后按新上限停止下载（`*.tmp` 残片已清）。其余 parquet 未落盘。

## 2. 字段 / 质量分布（part-000000 全量 100k 行 + 200 篇人工抽样）

- 字段：`text` string；`quality_score` double；`toxicity.label` int64 + `toxicity.score` double；`domain.single_label` string + `domain.multi_label` list；共 100,000 行（1 个 row group）。
- `quality_score`：min 0.900；p10 0.918；p25 0.944；p50 0.975；p75 0.986；p90 0.989；p99 0.991；max 0.996——**全表 ≥0.90**，只能作最低门槛用，对广告/伪原创几乎无区分力（`ad_d>=2` 的均值 0.961，`spun>=1` 0.957，整体 0.964）。
- `toxicity`：100,000/100,000 label=0，score 最大 0.01 → 全通过。
- `domain.single_label`（part0）：general 27,089；news 23,534；encyclopedia 9,363；finance 7,888；technology 7,694；law 6,739；education 6,490；dialogue 6,103；medicine 2,698；book 2,271；math 131。
- 文档长度：chars 中位 507、均值 685.6、p90 1,230、p99 3,497、max 73,041；tokenizer65k 抽样 2,000 篇：**0.5985 tok/char**，均值 421.2 token/篇（中位 299，p90 740，p99 2,012）→ part0 约 41.0M raw token。全 19 文件实测 raw = **773,817,777 token / 1,900,000 篇**（均 407.3 token/篇）。
- 规则命中（part0 全量 100k 篇，单信号命中率，**不是**最终 drop 率）：ad 17.48%、nav 12.99%、seo 11.23%、seo2 10.24%、boiler 8.99%、stock 2.90%、ad2 12.66%、weixin 2.51%、phone 1.79%、url 0.59%、qq 0.26%；template 0.19%、ai_template 0.10%、spun 2.35%、qa 4.76%、mt 12.55%；FFFD 0.34%、PUA 0.15%、ctrl 0.26%、mojibake 0.02%；CJK 非空格占比 <0.5 0.45%、<0.7 7.97%；chars<250 8.6%、<300 17.35%；文件内精确重复 0。
- 人工看 200 篇典型脏点：`股民福利来了!十大金股…点击查看>>责任编辑:李园` 尾缀（News 正文后）、`责任编辑/点击查看/免责声明/版权声明/当前位置/您所在的位置` 等 chrome、广告软文（BMW 金融方案、白酒、游学、期刊征稿、写字楼租售）、**个股研报/大盘复盘/“数据宝”资金流**等股民向内容、同义词替换伪原创（`中邦邦度铁途集团`、`物质情形`、`人的总称`、`赔本`）、多篇拼接文本（如 `侬智高…《超能一家人》…木瓜酶`）、网文/论坛/情感问答（dialogue）、个别 OCR/乱码（`饭丰靑尊` 等）、法律文书中的真实姓名/生日/住址（PII）。百科/教育/新闻/技术/医学正文质量总体正常（如 县级志/政策/考古/天气/车型/医疗科普）。

## 3. 清洗规则（整篇 drop；不做文本改写/mask）

规则在 `_cwt_build/cwt_rules.py`，按优先级首命中记 drop 原因：

| # | 规则 | 口径 |
|---|---|---|
| Q_quality | 质量门槛 | `quality_score < 0.91`（去掉底部 5.4% 文档 / 7.4% 字符；更低阈值如 0.93 会把 22% 正文字符一起砍掉且与脏无关，不取） |
| G_garble | 乱码 | 含 U+FFFD、PUA、控制符（除 `\n\t\r`）、GBK/latin mojibake |
| N_nonzh | 低中文占比 | CJK 字数 / 非空白字数 < 0.5 |
| S_short | 短页 | 全文 token（含 EOS）< **150**（≈<250 汉字；token 级，非字符） |
| T_spun_template | 模板/伪原创/敏感垃圾 | `spun` 词表、`ai_template` 名言拼贴、lorem/placeholder/TODO/待补充、gamble/adult/drug/cult 词表任一命中 |
| C_contact | 联系方式/外链 | 手机号/座机、QQ/微信号、http(s)/www/.com/.cn URL、`加微信|微信号|二维码|扫码|关注公众号` 等任一命中 |
| D_dialogue | 网文/论坛域 | `domain.single_label == "dialogue"`（6.1% 篇，主要是网文/论坛/情感问答；为保“知识/新闻正文”纯度而丢） |
| D_seo_ad_stock | SEO/广告/股民推荐 | 去重命中计数 `score = (ad≥2)+(ad≥3)+(seo≥2)+(seo≥3)+(boiler≥2)+(boiler≥3)+(stock≥2)+(stock≥3)`，`score ≥ 2` 丢。ad=audit KW['ad']+AD；seo=KW['seo']+SEO2；boiler=点击查看/责任编辑/免责声明/来源…；stock=股民福利/十大金股/涨停/主力资金/换手率/北向资金/研报评级等 |

- 没有 mask；**所有丢弃都是整篇**（不存在改写后重新编码导致的 token 漂移）。
- 与旧料重复/近似重复另由 pass2 处理（§5），不在本表。

## 4. pass1 结果（19 文件全量，10 进程并行）

| 项 | 值 |
|---|---:|
| 源 docs | 1,900,000 |
| 源 raw token（含 EOS） | 773,817,777 |
| pass1 保留 docs | 1,311,895（69.05%） |
| pass1 保留 token | 482,648,714（62.37%） |
| 耗时 | 248.9 s（10 worker） |

**drop Top（按“首命中原因”；docs / token；占 raw）**

| 原因 | docs | 占 raw docs | token | 占 raw tokens |
|---|---:|---:|---:|---:|
| S_short（<150 tok） | 159,552 | 8.40% | 21,058,496 | 2.72% |
| Q_quality（q<0.91） | 102,797 | 5.41% | 58,895,040 | 7.61% |
| D_seo_ad_stock | 97,378 | 5.13% | 61,444,452 | 7.94% |
| D_dialogue | 90,118 | 4.74% | 63,543,787 | 8.21% |
| T_spun_template | 60,846 | 3.20% | 46,526,315 | 6.01% |
| C_contact | 55,629 | 2.93% | 28,254,068 | 3.65% |
| G_garble | 13,515 | 0.71% | 9,105,996 | 1.18% |
| N_nonzh | 8,270 | 0.44% | 2,340,909 | 0.30% |
| **合计** | **588,105** | **30.95%** | **291,169,063** | **37.63%** |

## 5. 去重 / 旧料 overlap（全量 token 哈希）

- 哈希口径：`blake2b-128(token bytes, excl EOS)` 全文 hash；`p128`=前 128 token 字节的 blake2b-128。覆盖 **60,646,372** 条（full 与 p128 各一套，sorted V16）。
- 旧料索引（`_cwt_build/old_index/`，54 profiles，8 进程 94.1 s）：
  - `V17` = `cpt_v17_mix` 6 profiles：3,345,491 docs / 2,695,545,085 token；
  - `fixed2` = `corpus-v2-full-v8ianneal-fixed2` 35 profiles：37,406,385 docs / 26,032,902,507 token；
  - `old` = 13 个历史 used 视图（fixed2_wiki2、zhwiki_clean、fixed6_wiki_k12、fixed2_new_zh_mnbvc、v21_mnbvc_clean、v8i4_replay_math_clean、fixed2_new_foreign_math、code18d/fixed6_replay_code、v21_megamath、v21/v22_annual_report 等）：19,894,496 docs / 16,723,652,393 token。
- **overlap 结果（对 pass1 保留的 1,311,895 docs / 482,648,714 token）**：

| 旧料组 | full-hash 命中 docs / token | p128 命中 docs / token |
|---|---:|---:|
| V17 mix | 0 / 0 | 0 / 0 |
| fixed2 | **691,981 / 230,862,055** | **695,358 / 232,327,249** |
| old used | 0 / 0 | 0 / 0 |
| **union（去重后）** | **695,358 docs（53.0%）/ 232,327,249 token（48.13%）** | |

- 按 fixed2 profile 归因（`overlap_by_profile.json`）：**全部 691,981 full / 695,358 p128 命中 `fixed2/new_zh`**；其余 fixed2 profiles（new_encyclopedia/replay_zh/table_rag/new_zh_mnbvc/...）0 命中 → **CWT2.0-HQ 就是 fixed2 `new_zh`（v8i2_zh_clean__new_zh_ladder）的上游源**。
- new 内部重复：`dup_full` 16 docs / 5,193 tok；`dup_p128`（前 128 token 同、全文不同）1,026 docs / 420,380 tok → 去重后保留 **615,495 docs / 249,895,892 token**。
- 结论：**只保留新增部分**（overlap 全删）；CWT 新料 = **0.250B token**，低于 0.3–0.5B 目标下限。若要 ≥0.3B 新料，按当前 ~0.732B raw/文件的前缀留存率（raw→new 约 32.3%），需再处理 ~6 个文件（多下载 4–6 个 parquet，约 5–8 分钟 + 每文件 2 分钟 pass1）。（本轮按用户“优先英文/不要超过上限”的指示未继续加量。）

## 6. 校验 + 抽检

- 独立重读 4 个 shard（`_cwt_qa20.json.verify`）：tokens 80,000,707 / 80,000,355 / 80,000,497 / 9,894,333；docs 195,052 / 194,626 / 201,656 / 24,161；**每 shard EOS 数==docs、size==tokens×2、末 token=EOS、无相邻 EOS（最短篇 151 tok）**；total tokens 249,895,892 / docs 615,495 与 manifest 一致；`_all_ok=true`。
- **抽检 20 篇**（seed 20261271，均匀随机）：`docs_with_rule_flag=0/20`；平均 381.3 token（151–1,253）；平均 dirt_score 0.15（残留的单信号软词）。
  - 例：柑橘苗木/种子法、游戏《横冲直撞》、脑转移医疗科普、ETS 合作新闻、高校“四进四信”、新疆股权投资培训、1969 年税制改革、音乐学院团辅、伊朗导弹、美元储备货币、新华社宝马增资、中国制造物流、中英学位互认、南康自然保护区、中关村科技…
  - **人工复核残留（诚实备注）**：规则高精度优先，抽检 20 篇里约有 3 篇轻度残留：个股研报/最新价（`财信证券…给予银都股份买入评级…`，因 stock 命中不足 2 未丢）、期刊征稿式软文、以及同义词替换伪原创/拼接文（如 `中邦邦度铁途集团…赔本`）未被 `spun` 词表覆盖。残留率按人工 ~10–15%（弱信号），无硬广告/电话/QQ/URL/乱码级问题（规则层 0 命中）；属于本轮已知局限。
- `_cwt_stats.json` 含 pass1/pass2 全量统计与规则口径；`_cwt_qa20.json` 含逐篇抽检与校验。

## 7. 时间

- 下载 19 文件（2 路并行，hf-mirror）：约 15:05–15:14 CST ≈ 8 分钟（127MB/文件，30–40 s/文件/流）；随后按新上限停止。
- 抽样审计：part0 特征扫描 64.6 s + 200 篇人工审阅；旧料哈希索引建库 94.1 s + 合并（60.6M 条）。
- pass1 248.9 s；pass2 dedupe/overlap 24.7 s；manifest+QA ~10 s。

## 8. 局限与后续

1. **新料仅 0.250B**（去 fixed2 `new_zh` 重复后）；如用户需要 0.3–0.4B，可多下 4–6 个 parquet 按同管线续跑（`cwt_pass1.py` 支持 resume，`cwt_pass2.py` 重跑即可）；这会顺带提高 overlap 统计样本。
2. 规则只做整篇 drop、无改写；残留弱信号（研报/期刊软文/同义替换/拼接）约 10–15% 抽检可见，未做语义一致性检查；`law` 文书含真实姓名/地址（PII）——本轮保留为法律正文，如要求 PII 脱敏需另加。
3. 旧料 overlap 是 token 级 exact（full/p128）；同一文本若分词不同（空白/标点规范化差异）不会被认作 full 命中，故 overlap 为**下限**（但 fixed2 new_zh 是同一上游/同一 tokenizer，命中已很高）。
4. 未与 CWT 无关的其它新料（英文/百科）重复检查——见 `docs/data/cpt-new-english-20261221.md`。

## 9. 复现

```bash
cd /root/autodl-tmp/corpus-knowledge-cpt/_cwt_build
/root/miniconda3/bin/python -W ignore cwt_old_index.py            # 旧料 hash 索引 (94s)
/root/miniconda3/bin/python -W ignore cwt_pass1.py --workers 10   # 规则清洗+tokenize+hash (249s)
/root/miniconda3/bin/python -W ignore cwt_pass2.py                # 全局去重+旧料 overlap+写 shard (25s)
/root/miniconda3/bin/python -W ignore cwt_manifest_qa.py          # manifest/_cwt_stats/_cwt_qa20
```
