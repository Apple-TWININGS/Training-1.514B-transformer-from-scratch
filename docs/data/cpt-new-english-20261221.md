# cpt_new/english — 新英文 FineWeb-Edu 审计+去重+清洗 — 2026-12-21

> 机器：002（112 核 / 1TB 内存）。
> 源（只读）：`/root/autodl-tmp/new_src/fineweb_edu/000_00000.parquet`（HF `HuggingFaceFW/fineweb-edu`，config `sample/100BT`，hf-mirror 下载；2,153,444,469 B）。
> 输出：`/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/english/`（5 shards + manifest + stats + QA）。
> tokenizer：`/root/autodl-tmp/tokenizer65k/tokenizer.json`（vocab 65,536，EOS=1，uint16）。**不训练、不 commit。**
> 用户调整：中文 CWT 降到 ≤0.3–0.5B 后，优先做**新英文/百科**；本报告为新英文（FineWeb-Edu）；CWT 见 `docs/data/cpt-new-cwt-20261221.md`。

## 0. 一句话结论

只用 **1 个** FineWeb-Edu `sample/100BT` shard（`000_00000.parquet`，2.15 GB，**726,000 docs / 797,489,988 raw token**）：英文规则清洗后 665,019 docs / 776,865,741 token；再与旧料 token 哈希做全文+128-prefix 去重后，**新增保留 467,762,870 token / 226,836 docs（0.468B，5 shards，0.94 GB）**，落在 **0.4–0.8B clean token** 目标区间内（**0.468B**）；EOS/大小/空文档校验全 PASS，抽检 20 篇 0 规则命中。
**关键发现**：该 shard 与 fixed2 同源（FineWeb-Edu 旧池）重复很高——pass1 后 **437,737 篇（65.8% 篇）/ 308,090,242 token（39.65%）** 全文或 128-prefix 命中旧料：`fixed2/new_foreign_en`（full 322,254 / p128 323,270）与 `fixed2/replay_en`（full 108,255 / p128 121,155）；`V17 en` 30,615/31,551 为固定子集，`old used` 仅 2 篇 p128。去重后**新增 0.468B** 全是旧料里没有的文档（already 未包含在 V17 mix 的 en 中）。

## 1. 交付物

```
002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/english/
├── manifest.json / manifest.english.json   (1709 B)
├── _english_stats.json                     (pass1+pass2+规则)
├── _english_qa20.json                      (独立校验+抽检)
├── fineweb_edu-000.bin   100,000,454 tok / 47,078 docs  (200,000,908 B)
├── fineweb_edu-001.bin   100,003,228 tok / 48,590 docs  (200,006,456 B)
├── fineweb_edu-002.bin   100,001,669 tok / 50,017 docs  (200,003,338 B)
├── fineweb_edu-003.bin   100,001,130 tok / 47,570 docs  (200,002,260 B)
└── fineweb_edu-004.bin    67,756,389 tok / 33,581 docs  (135,512,778 B)
```
- **合计 467,762,870 token（含 EOS）/ 226,836 docs / 467,536,034 content token / 935,525,740 B（≈892 MiB）**。
- token 口径：`tokens`=uint16 个数含每篇 EOS=1；`content_tokens=tokens−docs`。
- 脚本/索引：`002:/root/autodl-tmp/corpus-knowledge-cpt/_cwt_build/`（`fw_audit.py`、`fw_pass1.py`、`fw_pass2.py`、`fw_manifest_qa.py`、`fw_overlap_prof.py`；旧料索引 `old_index/` 与 CWT 共用）；本地缓存 `.cache/cwt/fw/`、`.cache/cwt/result_en/`。
- 源只保留完整的一个 shard：`/root/autodl-tmp/new_src/fineweb_edu/000_00000.parquet`（2,153,444,469 B）。另外下过 `000_00001.parquet`、`000_00002.parquet`（hf-mirror）以留余量，但在本 shard 已达 0.468B（目标 0.4–0.8B）且时间优先时**停止并删除其 .tmp 残片**，未纳入 manifest；若需扩到 ~0.8B，按同管线再处理 1 个 shard 即可（见 §8）。

## 2. 源与抽样审计（FineWeb-Edu 000_00000）

- parquet：**726,000 rows / 726 row groups（每 row group 1,000 行）**；列 10 个：`text`, `id`(uuid), `dump`(CC-MAIN-2013-20 等), `url`, `file_path`, `language`(en), `language_score`, `token_count`(原始分词), `score`(float), `int_score`(0–5)。
- `int_score` 全量（pass1 统计）：3 = 628,783（86.6%）；4 = 96,629（13.3%）；5 = 588（0.08%）；**无 <3**，均值 3.0077 → 本 shard 已是 fineweb-edu 教育质量过滤后的高分池；本轮设 `int_score>=3` 门槛未额外去掉文档。
- 审计样本（seed 20261280，30 个随机 row group → 30,000 篇池中随机抽 **300 篇**全文 + 2,000 篇 overlap 估计）：
  - 规则命中：**OK 276/300（92.0%）**；E1_short 22（7.33%）、E4_spam_ad 1（0.33%）、E5_nonenglish 1（0.33%）；E2/E3/E6 0。
  - FFFD 0 篇、控制符 0 篇、CJK 混入 0 篇。
  - `token_count`(原始) 均值 878.0 / 篇 vs tokenizer65k（含 EOS）921.7 / 篇（+5%）；400 个 row group 的 `token_count` 均值 1,027.7 → 估计 raw ≈ 746.1M（原始分词口径）；本轮实际 tokenizer65k 精确 raw = **797,489,988**。
  - 质量/内容人工看：主体是教育/百科/科学/历史/语言/健康类正文（如 医学、物理、历史人物传记、国家公园、语言学、财经解释），质量总体高；但 FineWeb-Edu（even int_score 3–4）仍含少量：**伪科学/低质健康文**（"Acai berry diet…colon cancer"、"The Earth is flat…NASA images are doctored"）、**产品/affiliate 页**（Pololu 3pi Robot 商品、Solar radiation meters FAQ、Big Think 订阅 promo、Grape-Nuts 品牌故事、Acai 广告）、**站点导航残片**（"About Us - Career Center - Nano-Social Network…"）、以及圣经/布道类内容（Proverbs）。
- 抽样 overlap 估计（2,000 篇；token 级哈希）：union full **1,340（67.0%）** / p128 1,356（67.8%）；`fixed2` 同值，`v17` 88 / 91，`old` 0 → 与全量 pass2 的结论一致（见 §5）。

## 3. 清洗规则（整篇 drop；无文本改写/mask）

直接复用 `cpt_extra/general` 英文清洗模块 `extra_rules.clean_en`（`_extra_build/extra_rules.py`），按序：

| # | 规则 | 口径 |
|---|---|---|
| — | int_score >= 3 | shard 全部 ≥3，实际 0 drop（仅作质量门槛记录） |
| E1_short | 短篇 | `n_tokens < 200`（含 EOS，tokenizer65k） |
| E2_garble | 乱码 | 含 U+FFFD；strict mojibake（`Ã©`式、`â€`、`ï»¿`、`Â`…；不误伤合法重音）；控制符、PUA |
| E3_template | 模板 | `lorem ipsum`、`placeholder`、`insert … here`、`your name/message here`、`[insert`、`{{var}}`、`sample/dummy text` |
| E4_spam_ad | 硬广告/affiliate | very-strong 单信号（`viagra/cialis/payday loan/binary options/casino bonus/online casino/free spins/slot machine/order by phone/affiliate program/earn extra money/make money online/passive income/please share this text/50% off/no-risk free trial/free trial of` …）或 ≥2 个不同 strong 词（`buy now/order now/free shipping/discount code/limited time offer/…`） |
| E5_nonenglish | 非英语 | CJK 非空白占比 >5%，或西里尔+阿拉伯 >5% |
| E6_weird_low_alpha | 低字母比 | 非空白中字母 <40% 且无 CJK |

- 没有 mask，无文本改写。

## 4. pass1 结果（726 tasks = row groups；12 进程）

| 项 | 值 |
|---|---:|
| 源 docs | 726,000 |
| 源 raw token（含 EOS，tokenizer65k） | 797,489,988 |
| pass1 保留 docs | 665,019（91.60%） |
| pass1 保留 token | 776,865,741（97.41%） |
| 耗时 | 295.8 s（12 worker） |

**drop Top**（首命中原因；docs / token / 占 raw）：

| 原因 | docs | 占 raw docs | token | 占 raw tokens |
|---|---:|---:|---:|---:|
| E1_short（<200 tok） | 56,043 | 7.72% | 8,517,895 | 1.07% |
| E2_garble | 2,621 | 0.36% | 6,073,568 | 0.76% |
| E4_spam_ad | 1,188 | 0.16% | 3,580,024 | 0.45% |
| E3_template | 603 | 0.08% | 1,641,047 | 0.21% |
| E5_nonenglish | 525 | 0.07% | 802,112 | 0.10% |
| E6_low_alpha | 1 | 0.00% | 9,601 | 0.00% |
| **合计** | **60,981** | **8.40%** | **20,624,247** | **2.59%** |

## 5. 去重 / 旧料 overlap（全量 token 哈希）

- 口径：`blake2b-128(token bytes excl EOS)` 全文；`p128` = 前 128 token 字节的 blake2b-128。与 CWT 共用旧料索引（`_cwt_build/old_index/`）：V17 mix 6 profiles（3,345,491 docs / 2.70B tok）；fixed2 35 profiles（37,406,385 docs / 26.03B tok）；old used 13 views（19,894,496 docs / 16.72B tok）；union 60,646,372 条。
- **overlap 结果（对 pass1 保留 665,019 docs / 776,865,741 token）**：

| 旧料组 | full-hash 命中 docs / token | p128 命中 docs / token |
|---|---:|---:|
| V17 mix（en） | 30,615 / 16,270,481 | 31,551 / 18,464,969 |
| fixed2 | **430,509 / 288,267,684** | **437,736 / 308,088,499** |
| old used | 0 / 0 | 2 / 3,385（v21_megamath） |
| **union（去重后）** | **437,737 docs（65.8%）/ 308,090,242 token（39.65%）** | |

- 归因：`fixed2/new_foreign_en` full 322,254 / p128 323,270；`fixed2/replay_en`（en_edu）full 108,255 / p128 121,155；`v17/en` full 30,615 / p128 31,551（= 旧 en 切片 & replay_en 子集）；其余 profiles 0。→ 该 FineWeb-Edu 100BT shard 的 66% 篇已存在于 fixed2 英文旧池（new_foreign_en 是旧 FineWeb-Edu 去重版；replay_en 的 en_edu 是 FineWeb-Edu 10BT），**新内容约三分之一**。
- new 内部重复：`dup_full` 311 docs / 647,592 tok；`dup_p128` 135 docs / 365,037 tok。
- **最终保留 226,836 docs / 467,762,870 token**（= 776,865,741 − 308,090,242 − 1,012,629）。
- 与 CWT/中文无关；未与百科/其它新料交叉去重（暂未做中文百科）。

## 6. 校验 + 抽检

- 独立重读 5 个 shard（`_english_qa20.json.verify`）：tokens 100,000,454 / 100,003,228 / 100,001,669 / 100,001,130 / 67,756,389；docs 47,078 / 48,590 / 50,017 / 47,570 / 33,581；**每 shard EOS 数==docs、size==tokens×2、末 token=EOS、无相邻 EOS（最短篇 201 tok）**；总 tokens 467,762,870 / docs 226,836 与 manifest 一致；`_all_ok=true`。
- **抽检 20 篇**（seed 20261281，均匀随机）：`docs_with_rule_flag=0/20`；平均 **2,102.4 token**（266–6,526）；CJK 混入 0。
  - 例：Madame John’s Legacy（历史建筑）、Juvenile arthritis 医学、Joshua Tree National Park、Hugo de Vries（百科传记）、NASA Mars、Statue of Liberty、Bitcoin 起源、BRICS Summit、Lewy body disease、Liquidambar styraciflua 植物、语言学/语言学史、教育/课程、网络安全…
  - **人工复核残留（诚实备注）**：规则高精度优先，抽检 20 篇里约有 2 篇轻度残留：1 篇开头带站点导航式 `About Us - Career Center - Nano-Social Network - Nano Consulting - My Account…`，1 篇 `EGGS . . . Can be HEALTHY for you!` 式食品软广；另审计 300 篇中可见少量伪科学/affiliate 页（acai berry、flat earth、商品 FAQ、Big Think promo、Grape-Nuts 品牌文）——属 FineWeb-Edu 本身的少量低质尾；本轮规则未覆盖语义软文，残留率按人工 ~5–10%（轻度，无乱码/硬广告/模板级问题）。
- `_english_stats.json` 含 pass1/pass2 全量；`_english_qa20.json` 含逐篇抽检与校验。

## 7. 时间

- 下载 000_00000.parquet（2.15GB，hf-mirror）：15:13:46 → 15:20:19 CST ≈ **6.5 分钟**（~5.5MB/s）。
- 审计抽样 + 2000 篇 overlap 估计：`fw_audit.py` 约 1–2 分钟。
- pass1 295.8 s（726 row groups，12 worker）；pass2 15.2 s；manifest+QA ~10 s。
- 旧料 hash 索引 94.1 s（8 进程，与 CWT 共用，已计入 CWT 报告）。

## 8. 局限与后续

1. 本 shard 与 fixed2 英文旧池 overlap 高（65.8% 篇 / 39.65% token）→ 只有 0.468B 新料；若需上限 ~0.8B，再处理 1 个 `sample/100BT` shard（`000_00001`，2.15GB，下载 ~7 分钟 + pass1 ~5 分钟 + pass2 ~1 分钟）即可，预计新增 ~0.4–0.47B 达 ~0.8–0.9B（超过 0.8 则按 cap 切）；本轮按“英文 0.4–0.8B 目标已满足 + 时间优先”未继续。
2. `extra_rules.clean_en` 为高精度保守规则：不删语义伪科学/软文/站点导航残片（见 §6 人工残留 ~5–10%）；如要更干净可加 LLM 分类或更激进 ad/boiler 规则，但会损保留率。
3. 去重为 token 级 exact(full)+p128；同文不同分词不会命中（overlap 下限）；未对 Fixed2 全部内容做文本级 fuzzy 去重。
4. 只用了 sample/100BT 的 1 个 shard，`sample/10BT` / 350BT 未用；未使用旧 ladder/ultrafine/megamath 作为新英文源。
5. 未做新百科（本轮时间不够；另 agent 正在做 zhwiki dump）；`docs/data/cpt-new-cwt-20261221.md` 为 CWT 交付。

## 9. 复现

```bash
cd /root/autodl-tmp/corpus-knowledge-cpt/_cwt_build
/root/miniconda3/bin/python -W ignore fw_audit.py                    # 抽样审计/overlap估计
/root/miniconda3/bin/python -W ignore fw_pass1.py --workers 12       # 295.8s
/root/miniconda3/bin/python -W ignore fw_pass2.py                    # 15.2s
/root/miniconda3/bin/python -W ignore fw_manifest_qa.py              # manifest + QA
```
（旧料 hash 索引：`cwt_old_index.py`；归因：`fw_overlap_prof.py`。）
