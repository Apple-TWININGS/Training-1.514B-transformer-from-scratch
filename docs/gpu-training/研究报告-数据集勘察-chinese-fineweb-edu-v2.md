# 数据勘察报告：`opencsg/chinese-fineweb-edu-v2`

勘察时间：本次会话。所有数字都来自一次可复现的真实调用（HF Hub API / datasets-server / 远端 parquet 字节范围读取）。
脚本落在 `_probe/`：`count_v2_sources.py`、`fast_reader.py`、`run_exact_final.py`、`xcheck.py`、`char_share.py`、`final_data.py`。
产物 JSON：`_probe/v2_source_exact_final.json`、`_probe/ic2_per_industry.json`。

---

## 0. 先给结论（会改变你下一步动作的三条）

1. **`source` 不是体裁标签，是"上游数据集来源"标签，一共只有 8 个取值。** v2 里**没有任何体裁/行业字段**。想拿体裁标签，必须外挂别的数据集（见第三节）。
2. **CCI3 只占 18.65%，不是主体。** 你"抽样看到的 source 全是 CCI3"是**采样偏差**，不是数据真相：每个 parquet 文件的**头 55,991 行固定是 CCI3 块**，所以任何"取文件开头 / 取第一个 shard 前几行"的抽样都会 100% 命中 CCI3。最大的来源是 `IndustryCorpus2`（25.42%）。
3. **好消息：每个文件都是全量的 ~1/625 缩影。** 625 个文件里，8 个来源的**顺序固定、每文件行数几乎一致**（差异仅 ±1~2 行）。所以"连续取前 N 个 shard"是**无偏**的；"取每个文件的头部"是**严重有偏**的。你那 7.0B token 切片如果是整文件连续取的，混合比例就等于全量比例。

---

## 一、`source` 取值分布

### 1.1 主方法（精确，全量 625 文件逐个核）

**方法**：用 pyarrow 通过 HTTP Range 只读每个 parquet 的 **footer 元数据**（不读数据体）。`source` 列每 1000 行一个 row group，且 row group 内取值唯一，因此 footer 里该列 chunk 的 `statistics.min == max` 就直接给出该 row group 的 source；把 `num_rows` 累加即得。625 文件 × 301 row group = 188,125 个 row group 全部覆盖，其中 4,375 个 `min != max` 的**边界 row group**（每文件恰好 7 个 = 8 个来源之间的 7 条缝）再单独读该 row group 的 `source` 列计数。

**校验**：8 个取值行数之和 = **187,668,844**，与 `datasets-server /size`、`/info` 报告的 `num_rows` **逐位相等**；`errors` 为空。

| source | 行数（精确） | 占全量比例 | 我用的方法 |
|---|---:|---:|---|
| `IndustryCorpus2` | 47,703,079 | 25.4188% | 625 文件全 footer 统计 + 4,375 边界 row group 实读 |
| `CCI3` | 34,993,984 | 18.6467% | 同上 |
| `TeleChat` | 28,390,543 | 15.1280% | 同上 |
| `ChineseWebText` | 22,845,052 | 12.1731% | 同上 |
| `wanjuan` | 21,607,483 | 11.5136% | 同上 |
| `SkyPile` | 19,390,950 | 10.3325% | 同上 |
| `WuDao` | 8,747,754 | 4.6613% | 同上 |
| `MiChao` | 3,989,999 | 2.1261% | 同上 |
| **合计** | **187,668,844** | **100%** | — |

`source` 是 `string_label` 类型，`n_unique = 8`，`nan_count = 0`，无缺失、无空值。

### 1.2 交叉验证（独立第二方法）

`datasets-server /statistics?column=source` 返回 `"partial": true`，`num_examples = 1,201,084` —— 这是 HF **viewer 的部分索引**，不是全量 187.7M。缩放系数 `k = 187668844 / 1201084 = 156.24955789936425`。

| source | 我实测精确行数 | viewer 采样行数 | 采样×k | 相对偏差 |
|---|---:|---:|---:|---:|
| IndustryCorpus2 | 47,703,079 | 305,300 | 47,702,990 | 1.9 ppm |
| CCI3 | 34,993,984 | 223,964 | 34,994,276 | 8.3 ppm |
| TeleChat | 28,390,543 | 181,700 | 28,390,545 | 0.1 ppm |
| ChineseWebText | 22,845,052 | 146,208 | 22,844,935 | 5.1 ppm |
| wanjuan | 21,607,483 | 138,288 | 21,607,439 | 2.0 ppm |
| SkyPile | 19,390,950 | 124,104 | 19,391,195 | 12.6 ppm |
| WuDao | 8,747,754 | 55,984 | 8,747,475 | 31.9 ppm |
| MiChao | 3,989,999 | 25,536 | 3,989,989 | 2.6 ppm |

两法一致到 **<32 ppm**，互相独立，可放心使用 1.1 的数字。
另：`/filter?where="source"='CCI3'` 三次调用都返回 `num_rows_total = 223,964`，与 `/statistics` 的采样值一致 —— 说明 **filter 走的是同一个 viewer 部分索引，不能当全量计数用**。

### 1.3 行占比 ≠ token 占比（重要）

各来源文本长度差得很远。我从 `/filter` 每个来源取 100 行测字符长度（viewer 索引本身是按比例抽样，可代表全量）：

| source | 行占比 | 平均字符数 | 中位字符数 | 估计字符占比 |
|---|---:|---:|---:|---:|
| IndustryCorpus2 | 25.419% | 2483.1 | 1785 | **35.96%** |
| CCI3 | 18.647% | 2126.7 | 1649 | 22.59% |
| TeleChat | 15.128% | 1727.5 | 1307 | 14.89% |
| SkyPile | 10.333% | 1505.8 | 1136 | 8.86% |
| ChineseWebText | 12.173% | 1202.2 | 893 | 8.34% |
| WuDao | 4.661% | 1703.4 | 1257 | 4.52% |
| wanjuan | 11.514% | 397.8 | 309 | **2.61%** |
| MiChao | 2.126% | 1847.2 | 1408 | 2.24% |

注意两点：`IndustryCorpus2` 的 token 份额（~36%）远高于行份额（25%）；`wanjuan` 行数排第 5，但**平均只有 397.8 字符**，token 份额只有 ~2.6%，是行数占比的 1/4。**按行数配比会系统性高估 wanjuan、低估 IndustryCorpus2。**

全量字符数估计：Σ(行数 × 均长) ≈ **329.4B 字符**。README 自称"约 420B tokens"，量级自洽（329B 汉字字符在不同 tokenizer 下折合数百 B token）。此为 100 行采样外推，非精确值。

### 1.4 文件内部结构（解释你的采样偏差）

- 每文件 301 个 row group，每 row group 1000 行；每文件 300,270 或 300,271 行（94 个文件是 300,271，531 个是 300,270）。
- 每文件 8 个 source 块，**顺序恒定**：
  `CCI3 → IndustryCorpus2 → MiChao → WuDao → TeleChat → SkyPile → wanjuan → ChineseWebText`
- 每文件的 CCI3 块 = 55,991 行（占文件头部 18.6%），625 个文件全部如此。
- 每文件精确计数只有 **9 种签名**（差异来自边界 row group 里 ±1~2 行的错位），所以"每个文件 = 全量缩影"成立。
- **推论**：`datasets-server /first-rows` 返回的是 `data/00000.parquet` 的头部，必然是 CCI3；任何人肉抽样只要从文件头读，都会误判成"全是 CCI3"。

### 1.5 v2 全量基本参数

| 项 | 值 | 来源 |
|---|---|---|
| parquet 文件数 | 625（`data/00000.parquet` … `data/00624.parquet`） | `HfApi.list_repo_tree` |
| 磁盘占用 | 607,116,331,432 B = 607.12 GB | 同上，与 `/size` 的 `num_bytes_parquet_files` 逐位相等 |
| 行数 | 187,668,844 | `/size`、`/info`、我逐文件累加，三者一致 |
| 字段 | `text`(string), `score`(float64), `__index__`(int64), `source`(string) | parquet schema 实读 |
| config / split | 只有 `default` / `train` | `/splits` |
| `score` 范围 | 0.6001 ~ 1.18262，mean 0.70086，median 0.68945 | `/statistics`（采样） |
| `__index__` 范围 | 0 ~ 220,516,948 | `/statistics`（采样） |
| card license | `apache-2.0`（但 README 正文另有商业授权要求，见下） | `/api/datasets?full=true` |

---

## 二、v2 与 v1 的差别（引原文）

对比对象：v1 = `opencsg/chinese-fineweb-edu`，v2 = `opencsg/chinese-fineweb-edu-v2`。**两者字段和 source 机制完全不同。**

### 2.1 实测字段与结构差异

| 项 | v1 `chinese-fineweb-edu` | v2 `chinese-fineweb-edu-v2` |
|---|---|---|
| 字段 | **只有 `text`（1 列）** —— parquet schema 实读 | `text`, `score`, `__index__`, `source`（4 列） |
| source 存放位置 | **目录名**：`IndustryCorpus/ Skypile/ cci2/ map/ tele/` | **`source` 列** |
| source 取值数 | 5（目录） | 8（列值） |
| 文件数 | 302 | 625 |
| 磁盘 | 311,441,994,935 B = 311.44 GB | 607,116,331,432 B = 607.12 GB |
| 行数 | 302 × 300,000 = **90,600,000**（每文件 300,000 行、**1 个 row group**） | **187,668,844**（每文件 ~300,270 行、301 个 row group） |
| score 字段 | **无** | 有（0.6~1.18） |
| 可见去重/打分明细 | 无 | `__index__` 指向过滤前语料的全局位置 |

v1 五个 source 目录实测：

| 目录 | 文件数 | 字节 | GB |
|---|---:|---:|---:|
| `IndustryCorpus/` | 79 | 73,205,279,651 | 73.21 |
| `Skypile/` | 42 | 30,877,384,654 | 30.88 |
| `cci2/` | 17 | 15,923,883,026 | 15.92 |
| `map/` | 46 | 86,675,668,512 | 86.68 |
| `tele/` | 118 | 104,759,779,092 | 104.76 |
| 合计 | 302 | 311,441,994,935 | 311.44 |

**关键差异：v1 的 source 只能从路径推，走到 HF datasets 库里 `source` 信息就丢了**（`/info` 显示 v1 只有 `text` 一列）。v2 把它显式落成了列。

### 2.2 v2 README 原文（英文部分）

> "**Chinese Fineweb Edu Dataset V2** is a comprehensive upgrade of the original Chinese Fineweb Edu... With a dataset size of **188 million entries (approximately 420 billion tokens)**, Fineweb Edu v2 not only increases the volume but also optimizes the data filtering methods and scoring models..."

> "## Enhanced Scoring Model
> In the Chinese Fineweb edu v2 version, the data selection scoring model has undergone a significant upgrade, utilizing the larger and more powerful **OpenCSG csg-wukong-enterprise V2** model. The training data for this model has been increased to **1 million entries**, covering a variety of text types such as books, news, blogs, and **25% English data**. Compared to the previous version, the csg-wukong-enterprise V2 model boasts a larger parameter count and deeper semantic understanding..."

> "## Prompt Improvements
> During the construction of the Fineweb2 dataset, the data filtering process was particularly crucial. To ensure that only text with real educational value and practicality was selected, we carefully optimized the design of the prompts used for data filtering."

> "After merging all data, the sample score distribution was as follows: **texts with scores of 3 and above were selected**, totaling 188 million entries (about 420 billion tokens)."

> "## Expanded Data Sources
> The range of data sources for the Fineweb2 dataset has been further extended. Compared to the original Fineweb, **Fineweb2 introduces massive datasets from various fields and sources, including Industry2, CCI3, michao, wanjuan1.0, wudao, and ChineseWebText**. These datasets cover a broader range of industries and domains, enhancing the diversity and applicability of the dataset."

> "## License Agreement
> Usage of the Chinese Fineweb Edu dataset requires adherence to the **OpenCSG Community License**... For commercial use, please send an email to lorraineg@opencsg.com and obtain permission."

### 2.3 v1 README 原文（英文部分）

> "**Chinese Fineweb Edu** dataset is a meticulously constructed high-quality Chinese pre-training corpus... Ultimately, the dataset contains approximately **90 million high-quality Chinese text entries, with a total size of about 300GB**."

> "1. **Educational Value Assessment**: Initially, the **csg-wukong-enterprise** scoring model was used to evaluate the educational value of the samples... In the preliminary selection phase, we selected approximately **100,000 high-scoring samples**.
> 2. **Scoring Model Training**: Using these 100,000 samples, **a BERT model** was trained to score a larger pre-training dataset...
> 3. **Data Selection**: Next, the trained BERT model was used to comprehensively score the raw data, **retaining only data with a score greater than 4**...
> 4. **MinHash Deduplication**: To avoid the negative impact of duplicate content on model training, the dataset was deduplicated using the **MinHash** algorithm."

> "## Original Data Sources
> ... The main data sources include:
> - **CCI2-Data**... A high-quality and reliable Chinese safety dataset...
> - **SkyPile-150B**... A large-scale dataset with 150 billion tokens sourced from the Chinese internet...
> - **IndustryCorpus**: A Chinese pre-training dataset covering multiple industries, containing **1TB of Chinese data**...
> - **Tele-AI** ([TeleChat-PTD]): ... approximately **270 million** pure Chinese texts...
> - **MAP-CC**: A massive Chinese pre-training corpus..."

### 2.4 v1→v2 改了什么（对照实测）

| 维度 | v1 | v2 | 说明 |
|---|---|---|---|
| 上游来源 | CCI2-Data, SkyPile-150B, IndustryCorpus, TeleChat-PTD, MAP-CC（5 个） | Industry2/IndustryCorpus2, CCI3, michao, wanjuan1.0, wudao, ChineseWebText, SkyPile(残留), TeleChat(残留)（8 个） | README 明确写 v2 新增 Industry2 / CCI3 / michao / wanjuan1.0 / wudao / ChineseWebText |
| 打分模型 | csg-wukong-enterprise + 自训 BERT 二段式 | csg-wukong-enterprise **V2** + 自训 BERT，训练数据 100 万条（含 25% 英文） | README 原文 |
| 保留阈值 | "score greater than 4" | "scores of 3 and above" | README 原文；v2 放宽了 |
| 规模 | ~90M 行 / ~300 GB | 188M 行 / 607 GB | README + 实测 |
| 元数据 | 无 score / source / index 列 | 加了 `score` / `__index__` / `source` | parquet schema 实读 |
| 去重 | MinHash | README 说"经过严格的筛选和去重处理"（未给算法名） | — |
| 许可 | card `apache-2.0` + README 要求 OpenCSG Community License | 同 | 两版 card 与正文都自相矛盾，见第四节 |

**注意**：README 里写 v2 来源含 "Industry2"，但实测 `source` 列的值是 **`IndustryCorpus2`**（不是 `Industry2`，`Industry2` 的 filter 计数 = 0）。v1 的目录名 `IndustryCorpus` 与 v2 的列值 `IndustryCorpus2` 不是同一个上游（前者是 v1 版行业语料，后者是 BAAI/IndustryCorpus2）。

### 2.5 还有更新的版本（都被 README 标注 deprecated）

| repo | 相对 v2 的变化（README/API 原文摘录） | 规模 |
|---|---|---|
| `opencsg/Fineweb-Edu-Chinese-V2.1` | "introduces two new data sources, **map-cc** and **opencsg-cc**, and retains data with scores ranging from **2 to 3**"；按分数分目录：`4-5` 70 GB / 17,790,513 行，`3-4` 800 GB / 289,975,835 行，`2-3` 1.4 TB / 649,842,063 行 | 29,286 个文件；`/size` 返回失败（见第四节） |
| `opencsg/Fineweb-Edu-Chinese-V2.2` | 加 SFT config：`sft_qa` / `sft_context`；pretrain config 含 `score_4_5` / `score_3_4` / `score_2_3` | 见 card |
| `opencsg/Fineweb-Edu-Chinese-V2.3` | "23.04 万条高质量中文教育 QA pairs"，同为 Alpaca/Messages/Messages-no-sys 三种格式 | 100K<n<1M |

两版 v1/v2 的 README 顶部都写着：`"This version is deprecated. We recommend you to use the newest version Fineweb-edu-chinese-v2.1 !"`。

---

## 三、带体裁/行业标签的替代语料

### 3.1 `BAAI/IndustryCorpus2` —— 唯一"开箱即用的体裁标签"，推荐

**它就是按行业分好类的，而且标签已经落在行里。**

- **标签体系**：30 个行业目录（README 声称 31 类，实测只找到 **30 个目录**，见第四节）。路径结构 `<industry>/<lang>/<tier>/rank_NNNNN.parquet`，lang ∈ {`chinese`, `english`}，tier ∈ {`high`, `middle`, `low`}（质量分层）。
- **字段（13 列，实测 `/info`）**：`text`, `alnum_ratio`, `avg_line_length`, `char_rep_ratio`, `flagged_words_ratio`, `max_line_length`, `num_words`, `perplexity`, `quality_score`, `special_char_ratio`, `word_rep_ratio`, `_id`, **`industry_type`**。
- **`industry_type` 是中文行业名，每个子集单值**：实测 `BAAI/IndustryCorpus2_finance_economics` → `{"金融_经济": 822111}`，`n_unique = 1`；`BAAI/IndustryCorpus2_news_media` → `{"新闻传媒": 1383339}`，`n_unique = 1`。
- **质量：还有独立的质量分**。`quality_score` 在金融子集里 min 4.00391 / max 4.52734 / mean 4.12714；README 说打分模型也是 bge-m3，与 GPT-4 判断一致率 90%。
- **实测规模**：3,203 个 parquet，**1,844,807,034,612 B = 1.845 TB**；其中 **中文 557.93 GB（709 文件）/ 英文 1,286.87 GB（2,494 文件）**。
- **许可**：card `apache-2.0`，但 **`gated: "auto"`** —— 主 repo `BAAI/IndustryCorpus2` 需要登录并接受条款（`extra_gated_prompt`: "You agree to not use the dataset to conduct experiments that cause harm to human subjects."；`extra_gated_fields`: Company/Organization + Country）。
- **绕开 gating**：30 个按行业切分的子 repo **`BAAI/IndustryCorpus2_<name>` 是不 gated 的**，README 原文：`"All our data repos have a unified naming format, f\"BAAI/IndustryCorpus2_{name}\", where name corresponds to the English name of the industry."`

**中文侧各行业实测体量（前 12，GB）：**

| industry | zh 文件 | zh GB | en 文件 | en GB |
|---|---:|---:|---:|---:|
| subject_education_education | 82 | 69.38 | 269 | 141.19 |
| medicine_health_psychology_traditional_chinese_medicine | 58 | 48.65 | 249 | 112.36 |
| law_judiciary | 59 | 41.20 | 172 | 94.05 |
| finance_economics | 51 | 40.85 | 95 | 49.57 |
| current_affairs_government_administration | 47 | 38.94 | 233 | 128.90 |
| computer_communication | 42 | 33.67 | 113 | 59.12 |
| real_estate_construction | 40 | 32.84 | 56 | 30.56 |
| film_entertainment | 38 | 32.33 | 181 | 104.77 |
| literature_emotion | 31 | 27.93 | 81 | 43.55 |
| agriculture_forestry_animal_husbandry_fishery | 33 | 27.75 | 83 | 41.49 |
| other_manufacturing | 26 | 20.50 | 18 | 8.52 |
| tourism_geography | 23 | 19.14 | 45 | 23.57 |

（其余 18 个行业 + 合计见 `_probe/ic2_per_industry.json`；中文侧最小的是 `other_information_services_information_security` 0.35 GB、`mathematics_statistics` 0.37 GB、`computer_programming_code` 0.74 GB。）

**能不能当分类器？能，而且 README 把配方都写出来了**（原文）：

> "Model training: ... we selected a **0.5B scale model**. Through comparative experiments, we finally selected **BGE-M3** and full parameter training as our base model"
> "Training hyperparameters: full parameter training, **max_length = 2048, lr = 1e-5, batch_size = 64, validation set evaluation acc: 86%**"
> "Data scale: **36K**"（分类标注数据，预训练语料占 90%，中英 1:1，用 LLM 多次判断取一致者作标签）

即：这是一个**34 类（30 行业 × 中英，或 30 类）× 86% 验证准确率**的现成分类器配方 + 现成标注语料。你可以直接用自己的 8 源数据当被分类对象。

**能不能当补充语料？能**，但注意 **gated + 中英混合**：中文部分 557.93 GB，比你现有 v2 的 607 GB 略小，但体裁标签质量高得多。

### 3.2 同类带体裁/行业标签的中文语料一览

| repo | 标签体系 | 实测规模 | 许可 | 当分类器 | 当补充语料 |
|---|---|---|---|---|---|
| `BAAI/IndustryCorpus2` | 30 行业目录 × {chinese,english} × {high,middle,low}；行内 `industry_type`（中文名）+ `quality_score` | 3,203 parquet / **1.845 TB**（zh 557.93 GB, en 1,286.87 GB） | apache-2.0，**gated=auto**（子 repo 不 gated） | **最佳**。36K 标注 + 86% acc 配方 | **最佳**。Apache-2.0 可商用 |
| `BAAI/IndustryCorpus`（v1） | 18 个行业短码目录（`agri/ai/auto/comp/edu/emo/film/fin/law/lit/math/med/new/politic/program/sport/tech/travel`）× {en,zh}；行内 `industry_type`（中文名，实测 viewer 里 = `农业`） | 1,302 文件 / **1.405 TB**（en 1,010.4 GB, zh 395.0 GB）；字段 `id, text, industry_type` | apache-2.0，**不 gated** | 可。标签比 v2 粗（18 类），但**无需申请** | 可。395 GB 中文，旧版质量分层缺失 |
| `liwu/MNBVC` | **17 个顶层体裁目录**：`code, forum, academic_paper, law, qa, crawler, patent, parallel, wiki, co_ann_report, math, news, book, blog, game, gov, medical` | 24,126 entries / **3.776 TB**（code 2,263 GB、forum 602 GB、academic_paper 444 GB…） | **MIT**，不 gated | 可，但标签只在路径上，**需自己落成列**；无 in-row genre 字段 | **最可商用的大体量补充**（MIT）。体裁极不均衡（code 占 60%） |
| `BAAI/CCI3-Data` | **无体裁标签**（安全/合规过滤语料） | 1,191 entries / **1.091 TB** | apache-2.0，**gated=auto** | 否 | 可（就是你 v2 里 CCI3 的原始上游） |
| `m-a-p/MAP-CC` | **无体裁标签** | 47 entries / **1.606 TB** | **cc-by-nc-nd-4.0** —— NC + ND，**不可商用、不可改** | 否 | **不建议**：NC/ND 与预训练语料的商用/衍生需求冲突，且已进 v2.1 |
| `CASIA-LM/ChineseWebText` / `ChineseWebText2.0` | 无体裁标签（质量分级） | 2,180.0 GB / 1,765.8 GB | 见 repo card | 否 | 可，但 **datasets-server 只暴露 1,000 / 2,000 行的 `test` split**，拿不到全量元数据 |
| `wanng/wanng-zh-webtext` | — | **不存在** | — | — | — |

**`wanng/wanng-zh-webtext` 的核实**：`https://huggingface.co/api/datasets/wanng/wanng-zh-webtext` → HTTP 401；`search=wanng-zh-webtext` → **NO RESULTS**；`search=zh-webtext` → 只命中 `shaowenchen/webtextqa_zh`(dl=128)。**该 repo 不存在，不要引用。**

**如果你的目标是"给 v2 的 7.0B token 切片打体裁标签"**，最省事的路径是：
`BAAI/IndustryCorpus2_<industry>`（不 gated）取中文 `high` + `middle` 分层的文本当训练集 → 按 README 的 bge-m3 配方微调一个 30 类分类器 → 对你自己的语料打标签。标签体系能和 v2 最大的来源（IndustryCorpus2，25.42% 行 / ~36% 字符）**对齐**，因为 v2 里那块本来就是从这个体系里抽的。

---

## 四、我没核到的 / 接口不好使的地方（报错原文）

### 4.1 datasets-server 接口

| 调用 | 结果（原文） |
|---|---|
| `GET /filter?dataset=opencsg/chinese-fineweb-edu-v2&config=default&split=train&where="source"='CCI3'&limit=1` | 首次 **HTTP 500 内部服务器错误**；重试 3 次后成功返回 `num_rows_total: 223964`。**该接口对已存在的值会随机 500，需要重试。** |
| 同接口，`where="source"='CCI4'` / `'cci3'` / `'michao'` / `'wanjuan1.0'` / `'wanjuan'` / `'wudao'` / `'SkyPile'` / `'telechat'` / `'TeleChat'` / `'mapcc'` / `'Industry'` / `'CCI6'` | 全部 **HTTP 500 内部服务器错误**（注意：`wanjuan`/`SkyPile`/`TeleChat` 等**确实存在**，却报 500；这是接口不稳，不是"值不存在"的证据） |
| 同接口，`where="source"='CC100'` / `'wiki'` / `'baike'` / `'news'` / `'web'` / `'CCI1'` / `'CCI2'` / `'CCI5'` / `'Industry2'` / `'Industry1'` / `'MAP-CC'` / `'industry'` | 返回 `num_rows_total: 0`（**这 12 个值确实不在 v2 里**） |
| `GET /statistics?...&column=source` | 成功，但 `"partial": true`，`num_examples = 1,201,084`。**只能拿到 viewer 部分索引的比例，拿不到全量行数**；且 `n_unique`/`frequencies` 在后续调用中一度返回 `null`（需重试 / 换解析方式）。 |
| `GET /splits?dataset=BAAI/IndustryCorpus2` | **HTTP 401 未经授权**（gated repo，datasets-server 拒绝） |
| `GET /statistics?dataset=BAAI/IndustryCorpus2_law_judiciary&...&column=industry_type` | **HTTP 500 内部服务器错误**（`finance_economics`、`news_media` 成功，`law_judiciary`、`subject_education_education` 失败） |
| `GET /first-rows?dataset=BAAI/IndustryCorpus2_finance_economics&...` | **HTTP 500**，正文：`{"error":"Parquet error: Scan size limit exceeded: attempted to read 874585821 bytes, limit is 300000000 bytes\n\nMake sure that\n\n1. the Parquet files contain a page index to enable random access without loading entire row groups\n2. otherwise use smaller row-group sizes when serializing the Parquet files\n"}` |
| `GET /size?dataset=opencsg/Fineweb-Edu-Chinese-V2.1` | `{"size":{...num_rows":0},"configs":[],"splits":[],"failed":[{"kind":"config-size","dataset":"opencsg/Fineweb-Edu-Chinese-V2.1","config":"default","split":null}],"partial":false}` —— **规模拿不到**（但 `/splits` 正常返回 `default/train`） |
| `GET /size?dataset=liwu/MNBVC` | **HTTP 500 内部服务器错误**（我改用 `HfApi.list_repo_tree` 实测得到 3.776 TB） |
| `GET /size?dataset=BAAI/CCI-Data` | **HTTP 501 未实现** |
| `GET /size?dataset=BAAI/IndustryCorpus2_<13 个子 repo>` | 返回 `num_rows=0, num_bytes=0`（未建索引）：`accommodation_catering_hotel, agriculture_forestry_animal_husbandry_fishery, artificial_intelligence_machine_learning, automobile, biomedicine, computer_communication, current_affairs_government_administration, electric_power_energy, film_entertainment, game, law_judiciary, literature_emotion, mathematics_statistics, real_estate_construction, sports, subject_education_education, technology_scientific_research` —— 这 17 个的**行数我没拿到**（字节数我用文件树实测补齐了） |

### 4.2 HF Hub API / 文件接口

| 调用 | 结果（原文） |
|---|---|
| `GET https://huggingface.co/datasets/BAAI/IndustryCorpus2/resolve/main/README_ZH.md` | HTTP **401**，正文：`Access to dataset BAAI/IndustryCorpus2 is restricted. You must have access to it and be authenticated to access it. Please log in.` 而同一 repo 的 `README.md` 可读。**中文 card 原文我没拿到**。 |
| `GET /api/datasets/<x>?full=true` 对 `liwu/MNBVC`、`BAAI/CCI3-Data`、`CASIA-LM/ChineseWebText`、`CASIA-LM/ChineseWebText2.0`、`BAAI/IndustryInstruction`、`BAAI/IndustryCorpus2_*` | 一律 **HTTP 401 未经授权**；但**去掉 `?full=true` 的普通调用成功**。这是接口行为差异，不是权限问题。 |
| `GET https://huggingface.co/api/datasets/BAAI/IndustryCorpus2/tree/main?recursive=true&expand=true&limit=1000` | **HTTP 400 Bad Request**（`limit=1000` + `expand=true` 组合不被接受，且 cursor 分页不可用）。改用 `HfApi.list_repo_tree(..., recursive=True, expand=True)` 才拿到全部 3,203 个文件。 |
| `GET https://huggingface.co/api/datasets/BAAI/IndustryCorpus2?full=true` 的 `siblings` | 不返回文件大小，只有文件名。**规模必须走 `tree`/`list_repo_tree`。** |

### 4.3 我没核到的（明确列出）

1. **每个 source 的 token 数（非行数）没精确测**。我用的是每源 100 行的字符长度外推（1.3 节的表）。要精确值需按 source 分组读 `text` 列，代价约等于全量下载。
2. **`BAAI/IndustryCorpus2` 各子 repo 的精确行数**：17/30 个子 repo 的 `/size` 返回 0；只有 13 个拿到了行数（`aerospace` 7,824,653；`computer_programming_code` 3,718,810；`finance_economics` 28,896,639；`fire_safety_food_safety` 1,254,232；`medicine_health_psychology_traditional_chinese_medicine` 58,423,230；`mining` 2,042,924；`news_media` 10,241,866；`other_information_services_information_security` 359,821；`other_manufacturing` 14,917,590；`petrochemical` 10,356,427；`tourism_geography` 14,281,271；`transportation` 10,128,153；`water_resources_ocean` 4,767,999）。这 13 个合计 167,213,615 行，**不是全量**。
3. **`IndustryCorpus2` README 自称"31 industry categories"，但我实测只有 30 个行业目录。** 原文：`"we ... redesign the industry categories, setting up 31 industry categories, basically covering the current mainstream industries"`，且其行业名映射表 `{...}` 里我数到 30 项。差 1 类的原因没核到。
4. **`IndustryCorpus2` 的 README 规模自述与实测不符。** 原文说 `"Data size: 1TB for Chinese and 2.2TB for English"`（其自表 Total 3276G），我实测 **中文 557.93 GB + 英文 1,286.87 GB = 1.845 TB**。差约 1.4 TB，原因没核到（可能是解压后/去重前口径）。
5. **`opencsg/chinese-fineweb-edu-v2` 的 `score` 语义没核到**：实测范围 0.6001~1.18262（不是 README 说的 0~5 分）。看起来是把 0-5 的 LLM 打分归一化或过了一个二分类器，**README 没有说明**，`score` 与"教育得分 3 分以上"的对应关系不明。用 `score` 做过滤前需要自己标定。
6. **license 自相矛盾**：v1/v2 的 card YAML 都写 `license: apache-2.0`，但 README 正文要求 `OpenCSG Community License` 且"商业用途需邮件申请"。**两者不一致，我按 card 记为 apache-2.0，但建议按更严的正文处理。**
7. **`liwu/MNBVC` 是否有 in-row 体裁列没核到**：我只确认了 17 个顶层目录名（体裁）与总体字节数，没读其内部文件 schema。
8. **v2.1 / v2.2 / v2.3 的 source 取值分布没核**：v2.1 有 29,286 个文件且按分数分目录，规模接口失败；`source` 是否有变化未验证。
9. **`BAAI/CCI3-Data`、`CASIA-LM/ChineseWebText` 的体裁标签体系没核**：前者确定无体裁标签；后者我只拿到 datasets-server 的 test split 规模，未核其完整字段。

---

## 五、给你那 7.0B token 切片的直接建议

1. **`source` 可以当 8 类"来源/分布"标签用**（便宜、无需训练），但**它不等于体裁**。它最像"上游数据集 ID"，混了来源和体裁两种语义：`wanjuan`/`SkyPile`/`CCI3`/`ChineseWebText`/`MiChao` 是来源，`IndustryCorpus2` 本身内部还有 30 个行业。
2. **想做真正的体裁分层**：走 3.1 的 bge-m3 方案，用 `BAAI/IndustryCorpus2_<industry>` 的中文 `high`/`middle` 分层当训练数据。你语料里 25% 行 / 36% 字符本来就是 IndustryCorpus2，标签体系天然对齐。
3. **别用行数配比来控 token 预算**：`wanjuan` 行占比 11.5% 但字符占比只有 2.6%。要按 1.3 节的字符占比配比，或自己实测每源 token 数。
4. **`score` 列别想当然当 0-5 教育分用**，先标定（第 4.3 节第 5 条）。
5. **重新抽样时避开文件头部**：每文件头 55,991 行固定是 CCI3。
