# cpt_extra/general — 英文/通用 + 多语言代码 replay 审计与清洗 — 2026-12-21

> 机器：002（112 核 / 1 TB 内存，`/root/autodl-tmp` 128G 可用）。
> 输出：`002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_extra/general/`（`en/` + `code/` + `manifest.json`）。
> 源（只读）：`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/`，manifest md5 `4a8ecfa54f3ad92cfca893b1b910fa03`，sha256 `24ee9d3a…60231`。
> tokenizer：`/root/autodl-tmp/tokenizer65k/tokenizer.json`（vocab 65,536，EOS=1，PAD=0，uint16）。
> **未改动** `cpt800m_round2` / `cpt800m_clean` / `fixed2` 任何源文件；未训练；未 commit。`cpt_extra/` 下已有其他 agent 的 `math/`，本报告只写 `general/`。

## 0. 一句话结论

四源全部可用，审计抽样 **1,130 条片段 + 1,130 篇整篇**（replay_en 300、new_foreign_en 200、extra_multilang_code 480（C++/Java/Go/Rust）、new_zh 150）。
交付 `cpt_extra/general/`：**英文/通用 160,002,389 token / 204,215 docs**（replay_en 100.0M + new_foreign_en 60.0M），**多语言代码 150,007,702 token / 82,187 docs**（C++ 50.0M / Java 40.0M / Go 30.0M / Rust 30.0M），合计 **310,010,091 token（含 EOS）/ 286,402 docs / 620 MB / 6 shards**。全部 shard 校验通过（`EOS 数 == 文档数`、`size == tokens×2`、末 token=EOS、无空文档/相邻 EOS），四源+交付 QA20×6 全 0 命中。
**new_zh 抽样后仍脏，剔除不用**；`replay_en` 存在明确的旧版重复：**dl_en 2.0B token（1,833,177 篇）100% 与 en_edu 文档哈希重复**（en_edu 自身另有 4.18% 多余副本），本交付的 replay 切片只从 en_edu 取且做哈希去重；`new_foreign_en` 与 replay_en 全量文档哈希 **0 重叠**、自身 0 重复。

## 1. 交付物

```
002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_extra/general/
├── manifest.json                 (3722 B; 另有同内容 manifest.general.json)
├── _extra_stats.json             (三源清洗+切片全量统计)
├── _extra_qa20.json              (独立校验 + 6 profile × 20 篇抽检)
├── _extra_code_stats.json        (extra_multilang_code 四语言全量清洗 stats)
├── _extra_code_slice_stats.json  (代码切片 stats)
├── _extra_en_replay_en_stats.json / _extra_en_new_foreign_en_stats.json
├── en/
│   ├── replay_en-000.bin          100,002,115 tok / 85,841 docs / 200,004,230 B
│   └── new_foreign_en-000.bin      60,000,274 tok / 118,374 docs / 120,000,548 B
└── code/
    ├── cpp__clean-000.bin          50,005,928 tok / 18,652 docs / 100,011,856 B
    ├── java__clean-000.bin         40,000,752 tok / 28,721 docs / 80,001,504 B
    ├── go__clean-000.bin           30,000,453 tok / 19,543 docs / 60,000,906 B
    └── rust__clean-000.bin         30,000,569 tok / 15,271 docs / 60,001,138 B
```
- token 口径：`tokens` = 文件中 uint16 个数（**含每篇末尾 EOS=1**）；`content_tokens = tokens − docs`。
- 代码“清洗后全池”备份（未切片，440.77M token）：`002:/root/autodl-tmp/corpus-knowledge-cpt/_extra_build/code_clean_full/`。
- 脚本：`002:/root/autodl-tmp/corpus-knowledge-cpt/_extra_build/`（`extra_rules.py`、`run_extra_code_002.py`、`run_extra_en_002.py`、`slice_code_002.py`、`build_extra_manifest_002.py`、`verify_extra_002.py`、`hash_overlap_002.py` 等）。
- 本地审计缓存：`.cache/cpt_extra_general_audit/`（抽样 `decoded_*.jsonl`、特征 `features_*.jsonl`、`summary_extra.json`、审阅单 `review_*.txt`、结果副本 `result/`）。

### 最终交付总表

| profile | docs | tokens(含 EOS) | content tokens | 字节 | 源 |
|---|---:|---:|---:|---:|---|
| `en/replay_en` | 85,841 | 100,002,115 | 99,916,274 | 200,004,230 | replay_en / en_edu 随机切片（去重） |
| `en/new_foreign_en` | 118,374 | 60,000,274 | 59,881,900 | 120,000,548 | new_foreign_en 随机切片 |
| `code/cpp` | 18,652 | 50,005,928 | 49,987,276 | 100,011,856 | extra_multilang_code / cpp |
| `code/java` | 28,721 | 40,000,752 | 39,972,031 | 80,001,504 | extra_multilang_code / java |
| `code/go` | 19,543 | 30,000,453 | 29,980,910 | 60,000,906 | extra_multilang_code / go |
| `code/rust` | 15,271 | 30,000,569 | 29,985,298 | 60,001,138 | extra_multilang_code / rust |
| **合计** | **286,402** | **310,010,091** | **309,723,689** | **620,020,182** | |

英文/通用小计 **160,002,389 tok / 204,215 docs**；多语言代码小计 **150,007,702 tok / 82,187 docs**；均在 100–200M 目标区间。

## 2. 输入源与规模（fixed2 manifest，2026-12-21 快照）

| profile | shards | docs | tokens(manifest=content) | 含 EOS token | 说明 |
|---|---:|---:|---:|---:|---|
| replay_en | 17 | 11,505,278 | 12,515,355,745 | 12,526,861,023 | `dl_en`(9 shards, 1,833,177 docs, 2.00B) + `en_edu`(8 shards, 9,672,101 docs, 10.52B) |
| new_foreign_en | 4 | 1,472,622 | 680,870,382 | 682,343,004 | `new_en_dedup__part-000..003`（与 replay 全量去重过） |
| extra_multilang_code | 4 | 265,717 | 610,068,513 | 610,334,230 | cpp 200.07M / java 150.16M / go 130.06M / rust 130.05M（含 EOS） |
| new_zh | 46 | —（未全量计） | 4,500,915,389 | — | **抽样后剔除，未用** |

`replay_en` 的 `dl_en`/`en_edu` 在 fixed2 中为指向 `corpus-v2-full-v8ianneal-code18d` 的软链；`extra_multilang_code` 为真实文件（`<lang>/clean__part-000.bin`）。

## 3. 审计方法

- 每源从 002 按 **token 加权随机 shard → 随机 token offset → 取到下一个 EOS（≤4096 token）** 得“片段”；同时向后回溯（上限 131,072 token）取**整篇**全文，解码后在本地抽特征 + 人工看审阅单。
- 样本量：**replay_en 300**（en_edu 262 + dl_en 38，按 token 份额）、**new_foreign_en 200**、**extra_multilang_code 480**（cpp 150 / java 113 / go 107 / rust 110）、**new_zh 150**（覆盖 42/46 shards）。共 1,130 片段 + 1,130 整篇。
- 另做**全量文档哈希重叠**（不 decode，blake2b-64 of doc token bytes）：`replay_en` 17 shards 全量 11,505,278 篇 + `new_foreign_en` 全量 1,472,622 篇；结果见 §5.4。
- 局限：token-offset 片段是对“token 位置”均匀的样本（长文档权重更大）；**按篇均匀**的保留率另由切片时真实抽取统计给出（§6）。英文广告/模板命中先按宽正则圈候选，再人工核对上下文；下文给出的“问题比例”以人工核对后口径为准，宽正则会另注明。

## 4. 审计发现 — 英文/通用

### 4.1 replay_en（300 抽样；片段 4096 槽位中 42/300 被截断；整篇中位 1,505、均值 4,897、最大 117,358 token）

| 项 | 结果 |
|---|---|
| 乱码 | **0/300** FFFD / 控制符 / PUA；mojibake 仅 1/300（`Itâ€™s`）；非英语 2/300（1 篇中英混排 CJK 16.7%，1 篇俄语导航垃圾 15.1%） |
| 模板 | lorem ipsum/placeholder 类 **0/300**；未见 `名人名言`/AI 内容农场模板；`E3_template` 实测 0/300（早期宽匹配 "to be determined" 是误报，已去掉） |
| 广告/affiliate | 硬广告人工确认 ~4/300（1.3%）：`BeforeItsNews … Natural Health Products … affiliate program … Order by Phone 888-809-8385 … Free Ebook`、糖尿病 SEO 拼贴（`Please share this text … mmol`）、Atlantis 旅游推广文、ZME 新闻订阅文；另有 6–8 篇轻量 newsletter/“Buy the book”/“click here” 引导（单信号，未达规则阈值，保留） |
| 网页 chrome/boilerplate | 50/300（16.7%）整篇含 ≥1 个 boilerish 词，但大多是正文中的 `sponsored/read more/log in` 等；**≥3 个不同 boiler 词仅 1/300**，无 cookie-wall/导航残片级文本；URL 44/300、email 12、phone 6 |
| 版权/许可提及 | 39/300（13%）`copyright/licence/creative commons` 提及，绝大多数是论文版权声明/引用（正常内容，非违规 license 正文）；未发现 Project Gutenberg 页眉页脚块 |
| 重复（源内） | 见 §5.4：`dl_en` 全量 2.0B token 与 `en_edu` 100% 哈希重复；`en_edu` 自身 381,972 个重复组（4.18% 篇为多余副本） |
| 过时/构成 | `dl_en` 为较旧的书/报告/政府指南类文本（旧式拼写、19 世纪书名常见），`en_edu` 为现代 FineWeb-Edu 网页（占 token 84%）；未见“旧版清洗残留”的特有脏标记 |

宽正则初筛（人工核对前，**多为误报**）：`ad` 类 31/300（主要是 `cheap/crypto/sex/betting` 在正文），`spam_combo` 44/300（`sex/weight loss` 等学术正文），`legal_pg` 38/300（`whereas`/`funeral` 等）——**不可当问题率引用**。

### 4.2 new_foreign_en（200 抽样；整篇中位 599、均值 575、最大 1,198 token）

| 项 | 结果 |
|---|---|
| 乱码 | 0 FFFD/ctrl/PUA；mojibake 1/200（`1 â€“ 1.7 ounces`）；无 CJK 混入 |
| 模板 | 0/200 lorem/placeholder |
| 广告 | E4 硬广告 1/200（`50% off for the first 24 hours` 教学资源推销文）；另 1 篇 `NewsRx six-week, no-risk free trial of Hepatitis Weekly` 试读推广文因仅 170 token 被 E1_short 丢 |
| boilerplate | 24/200（12%）含 ≥1 个 boilerish 词，多数是 `read more/contact us/campus program` 的正文用法；≥2 个不同词 1/200，≥3 个 0 |
| 版权/许可 | 11/200（5.5%）提及版权/CC，属正文；无 license 正文块 |
| 质量 | 题材为教育/百科/科普/健康/历史；URL 0、email 2、phone 3；无 wiki 表格残片（pipe 行 ≥5 仅 8/200，为正常表格） |
| 重复 | 全量 1,472,622 篇 0 重复组；与 replay_en（含 dl_en、en_edu）**0 篇/0 token 哈希重叠** |

**结论**：英文两个源整体干净，主要是噪声很少的教育/百科文本；问题是低比例硬广告、少量 mojibake/非英语/模板/极短篇。清洗以**整篇 drop**为主（见 §6.1）。

## 5. 审计发现 — 多语言代码（extra_multilang_code，480 抽样：cpp150/java113/go107/rust110）

整篇中位 6,549 token、均值 41,054、p90 109,317、最大 1,020,251（重尾：25% >32k token；token-offset 抽样天然偏大文件）。

### 5.1 主要问题（抽样，人工核对上下文）

| 问题 | 抽样命中（人工前） | 实际清理后（全池） | 说明/例子 |
|---|---:|---:|---|
| **license 残留** | 19/480（4.0%：cpp8/java4/go6/rust1） | **C3_license 5,358 docs（2.0%）** | 早期清洗只剥顶部头块，正文里仍有 GPL/Apache/MIT/BSD 全文或残句：`WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND…`、`This program is free software…`、`Copyright (C) 1997 - 2008 Astrodienst AG… All rights reserved.`、`Permission is hereby granted…`、Rust `\x20http://www.apache.org/licenses/LICENSE-2.0…` 字符串。整篇 drop |
| **autogen** | 118/480（24.6%，宽） | **C5_autogen 9,564 docs（3.6%）/ 83.2M token** | `// Code generated by protoc-gen-go. DO NOT EDIT.`、`Generated by the protocol buffer compiler`、`@Generated("…aws-java-sdk-code-generator")`、`Autogenerated from CppSourceCreator`、`Generated by Haxe`、`smithy-rs`、`rust-protobuf`、`Generated automatically by tolua++`、`AUTO-GENERATED FILE. DO NOT MODIFY`…（宽口径里的 `//nolint:`/`TODO Auto-generated method stub` 等 lint/模板提示未算 autogen） |
| **test 残留** | 宽 67/480（14%），精化后 C4_test：全池 **10,035 docs（3.8%）/ 41.5M token** | Rust 最重 8,089（17.2% docs） | Rust 主要是**文件末尾 `#[cfg(test)] mod tests`** 内嵌单测（33/110 篇）；Java `org.junit/@Test/assertEquals`；Go `package *_test`/`func Test`/`testing`；C++ gtest/gmock/Catch/Boost.Test/`EXPECT_*`/`ASSERT_*`。注意 **`check()`/`assert!()`/`CHECK(` 等生产代码用法大量误报**，精化后已排除（Rust 只按 `#[test]`/`#[cfg(test)]`/`mod tests`；C++ 需测试框架或 EXPECT/ASSERT 家族宏） |
| **secret** | 3/480 初筛（0.6%），**全部为误报**（`KEY_TOKEN`/`opCreateApiKey`/`AdminOperationToken`） | **C6_secret 365 docs（0.14%）/ 0.90M token** | 精化后按 `\b` 边界匹配真实形态：`passwd = "password"`、`SECRET_KEY = "secretKey"`、`amqp://messager:messager@…`、`-----BEGIN EC PRIVATE KEY-----`、`Bearer 31a165…`、`postgres://postgres:password@…`。**多为示例/占位/测试凭证**，少量像真 token/口令；保守整篇 drop（代价 0.14% 文档） |
| **乱码** | 0 FFFD/PUA；2 篇 cpp 有 1 个控制符（`\x0c` 换页 / char 字面量 `'\x96'`） | **C2_garble 28 docs（0.01%）** | 仅 FFFD / PUA / 控制符 >8 才丢；单个换页/合法字节字面量**不丢**（保留） |
| **超大/疑似拼接** | 抽样 25% >32k；最大 1,020,251 | **C7_huge（>200,000 token）63 docs（0.02%）/ 21.95M token（3.6%）** | 字体/位图数组（`std::vector<unsigned char> gCgTtf = {0x00,…}` 347k）、il2cpp 生成/合并文件、SIMD 宏大文件、`aavsop87` 系数表等；按“超长+数据块/amalgamation”整篇丢 |
| **CJK/非英注释** | 23/480（4.8%）有 CJK/俄文注释（cpp6/java12/go4/rust1） | **保留** | 是正常源码里的中文/日文/俄文注释，不是乱码；不丢 |
| **括号不平衡** | 33/480（6.9%）(|{}-balance|>2 或 ()/[] 类似) | 未作为 drop 规则 | 多来自字符串/注释/`#if`/模板，非真实截断证据；仅作提示 |
| **跨语言拼接** | other-language 标记 ≥3 仅 1/480（aws-sdk-go 生成文件） | 无专项规则（该篇已被 autogen drop） | 未见“多文件拼接”迹象；文档多为单个大文件 |

### 5.2 语言汇总（实际全量清洗，docs/token 含 EOS）

| lang | docs in→out | 文档保留 | tokens in→out | token 保留 | 主要 drop（docs / tokens） |
|---|---:|---:|---:|---:|---|
| cpp | 65,410→61,835 | 94.5% | 200,067,953→163,214,028 | 81.6% | C3_license 1,955 / 9.02M；C5_autogen 940 / 10.54M；C4_test 600 / 3.83M；C7_huge 37 / 13.33M；C6_secret 38 / 0.13M；C2 5 |
| java | 97,019→92,362 | 95.2% | 150,162,540→129,707,192 | 86.4% | C5_autogen 3,300 / 15.14M；C3_license 766 / 2.73M；C4_test 444 / 1.88M；C6_secret 142 / 0.32M；C2 4；C7 1 |
| go | 56,290→48,318 | 85.8% | 130,056,677→73,910,264 | 56.8% | C5_autogen 4,437 / 39.36M；C3_license 2,467 / 9.28M；C4_test 902 / 3.12M；C6_secret 150 / 0.38M；C2 5；C7 11 / 4.00M |
| rust | 46,998→37,789 | 80.4% | 130,047,060→73,933,633 | 56.8% | C4_test 8,089 / 32.73M；C5_autogen 887 / 18.16M；C3_license 170 / 0.87M；C6_secret 35 / 0.07M；C2 14；C7 14 / 4.24M |
| **合计** | **265,717→240,304** | **90.4%** | **610,334,230→440,765,117** | **72.2%** | C5_autogen 9,564；C4_test 10,035；C3_license 5,358；C6_secret 365；C7_huge 63；C2_garble 28 |

**提示**：Go/Rust token 保留率低，主因是它们被 autogen/内嵌单测/超大文件主导（Go C5 39.4M、Rust C4 32.7M）；C++/Java 保留率 82%/86%。这与抽样（token 偏置）里看到的“Go 45% docs autogen / Rust 37% docs 有 cfg(test)”一致方向（实际全池按篇为 7.9%/17.2%）。

## 6. 审计发现 — new_zh（抽样 150 篇：42/46 shards；整篇中位 466、均值 877、最大 8,366 token）→ **剔除不用**

仍脏，且与 001/002 之前 clean 版同类的**旧 web/百科/小说/OCR**混合：

| 问题 | 抽样命中 | 例子 |
|---|---:|---|
| 广告/营销 | `kw_ad` 22/150（14.7%） | “CY Lists … 拉脱维亚 WhatsApp 数据库 … 精准触达理想客户群”、短信/彩铃推广（`精彩彩信…和弦…MP3 G点图`） |
| SEO 堆叠 | `kw_seo` 27/150（18.0%） | 旧站导航/关键词堆叠、目录式页面 |
| 考试题/QA | 12/150（8.0%）；`choice_opts≥2` 5/150；`exam_answer` 11/150（7.3%） | 公考面试题、选择题/解析 |
| 机器翻译味 | `kw_mt` 23/150（15.3%） | 生硬直译句 |
| 伪原创 | `kw_spun` 10/150（6.7%） | 同义词替换/语序畸形 |
| 表格/数值 | 5/150（3.3%） | 旧网页表格、乱码数据 |
| 尾部参考/外部链接 | `ref_tail` 5/150（3.3%）；wiki refs 2/150（1.3%） | 参考资料/外部链接尾缀 |
| 乱码/符号垃圾 | FFFD 2/150（1.3%）；ctrl 1；`OBbH`/`XaEO`/`fpQz` 混入正文 | 扫描 OCR 噪声、控制符 |
| 其它脏 | 旧书/医学教材 OCR（标点残缺、异体字 `饭丰靑尊`、`延绝其…`）、**裁判文书含真实姓名/生日/住址**、网文小说段落、旧新闻/论坛帖 | 医疗/法律文本中的 PII 与 OCR 噪声并存 |

**结论**：new_zh 4.5B 不适合直接进 extra CPT 混料；本轮**明确剔除**（不产出、未抽它的 token 入包）。若后续需要中文，用已洗的 `cpt800m_round2/{code,mnbvc}` 或重洗 `new_zh`。

## 7. 清洗规则（最终，全部为整篇 drop；无文本改写/mask）

### 7.1 英文/通用（`extra_rules.clean_en`）

| # | 规则 | 口径 |
|---|---|---|
| E1_short | 极短 | 整篇 `n_tokens < 200`（含 EOS） |
| E2_garble | 乱码 | 含 U+FFFD；或 strict mojibake（`[ÃÂ][\x80-\xbfA-Za-z]`、`â€`、`ï»¿`、`æ/å/ä/é/ð[\x80-\xbf]`、`Â` 等；**不误伤 Châlons/São/João/papier-mâché 等合法重音**）；或控制符（排除 `\n\t\r`）、PUA |
| E3_template | 模板 | `lorem ipsum`、`placeholder`、`insert … here`、`your (name|email|message) here`、`[insert`、`{{var}}`、`sample/dummy text` |
| E4_spam_ad | 硬广告/affiliate | 强信号去重集合：或命中 very-strong（`viagra/cialis/payday loan/binary options/casino bonus/online casino/free spins/slot machine/order by phone/affiliate program/earn extra money/make money online/passive income/please share this text/50% off/no-risk free trial/free trial of` 等），或 ≥2 个不同 strong 词（`buy now/order now/free shipping/discount code/limited time offer/…`） |
| E5_nonenglish | 非英语/异文明垃圾 | CJK 非空白占比 >5%，或西里尔+阿拉伯合计 >5% |
| E6_weird_low_alpha | 异常低字母 | 非空白中字母占比 <40% 且无 CJK（抽样 0 命中） |

说明：英文**不做文本修改**（保留原文标点/大小写）；网页导航/版权提及/单个 “subscribe/read more” CTA 不算脏，不删（避免把正文中 “sponsored by/read more” 误杀）。**mask 数 = 0**（无此需求；与代码桶的 `<REDACTED>` 不同）。

### 7.2 多语言代码（`extra_rules.clean_code`）

| # | 规则 | 口径 |
|---|---|---|
| C1_short | 极短 | `n_tokens < 200` |
| C2_garble | 乱码 | FFFD、PUA、控制符（排除 `\n\t\r\x0c`）>8 个 |
| C3_license | license 残留 | SPDX / `Copyright (c) 20xx` / `Licensed under` / `Apache License, Version 2.0` / MIT / BSD `Redistribution…` / GPL/LGPL / MPL / `WITHOUT WARRANTIES OR CONDITIONS…` / `THE SOFTWARE IS PROVIDED` / `All rights reserved` / `This Source Code Form` 等 |
| C4_test | 测试残留 | cpp：gtest/gmock/Catch/doctest/Boost.Test/`TEST(_F|_P)(`/`EXPECT_*`/`ASSERT_*`/`TEST_CASE(`；java：`org.junit`/`@Test`/`@RunWith`/`extends TestCase`/`assertEquals`/Mockito；go：`package *_test`/`"testing"`/`func Test*`/`t.Error*`/testify；rust：`#[test]`/`#[cfg(test)]`/`mod tests`/`#[should_panic]` |
| C5_autogen | 生成代码 | `DO NOT EDIT`/`Do not edit`/`auto-generated`/`autogenerated`/`@Generated`/`Generated by the protocol buffer compiler`/`Generated by Haxe`/`smithy-rs`/`rust-protobuf`/`This file is/was generated`/`Code generated by`/`generated programmatically/automatically`/`machine generated`/`generated by gen*`/`automatically generated`/`generated from *.proto` |
| C6_secret | 凭证/secret | PEM private key、`AKIA…`、`LTAI…`、`sk-…`、`ghp_…`、`xox…`、`AIza…`、`\b(api_key|secret_key|access_token|auth_token|password|passwd|pwd|SECRET_KEY|accessKey|secretKey)\b\s*[:=]\s*["']…`、`Bearer …`、URL 内 `user:pass@`、`AWS_SECRET_ACCESS_KEY` |
| C7_huge | 超大文件 | `n_tokens > 200,000` 整篇丢（数据数组/amalgamation/生成物，见 §5.1） |

未设 mask（代码桶亦无文本替换；secret 直接整篇 drop）。未把 CJK 注释、括号不平衡当 drop。

## 8. 清洗执行结果与保留率

### 8.1 English（按 token-offset 审计抽样 vs 切片时按篇均匀真实抽取）

| 源 | 抽样（token 偏置，300/200 篇） | 切片真实抽取（随机篇序，去重后） |
|---|---|---|
| replay_en | drop 8/300 篇（2.7%），token 1.2% | 抽 93,525 篇 / 102,430,546 tok → 留 85,841 篇 / 100,002,115 tok；篇保留 **91.78%**，token **97.63%**；drop：E1_short 7,017、E2 379、E3_template 76、E4_spam 143、E5 69；哈希重复跳过 38 篇（57,314 tok） |
| new_foreign_en | drop 9/200 篇（4.5%），token 2.1% | 抽 135,880 篇 / 62,922,143 tok → 留 118,374 篇 / 60,000,274 tok；篇保留 **87.12%**，token **95.36%**；drop：E1_short 16,889、E2 346、E3_template 66、E4_spam 123、E5 82；重复跳过 0 |

> 按篇均匀时“极短（<200 tok）”占比较高：new_foreign_en 16,889/135,880=12.4% 篇（token 仅 4.1%）；replay_en 7,017/93,525=7.5% 篇（token 1.0%）。这是抽样与切片口径差异的原因。

### 8.2 代码：先全池清洗，再按语言预算随机切片

| lang | 全池清洗后 | 交付切片（目标） | 切片占清洗后 token | 交付 docs |
|---|---:|---|---:|---:|
| cpp | 61,835 docs / 163,214,028 tok | **50,005,928 tok**（50M） | 30.64% | 18,652 |
| java | 92,362 docs / 129,707,192 tok | **40,000,752 tok**（40M） | 30.84% | 28,721 |
| go | 48,318 docs / 73,910,264 tok | **30,000,453 tok**（30M） | 40.59% | 19,543 |
| rust | 37,789 docs / 73,933,633 tok | **30,000,569 tok**（30M） | 40.58% | 15,271 |
| **合计** | **240,304 docs / 440,765,117 tok** | **150,007,702 tok** | 34.03% | **82,187** |

- 切片 = 清洗后池内**随机篇序**（numpy PCG64，seed 20261243 起按 lang 派生）+ 固定预算；**未再按长度筛选**，最大篇仍 ≤197,209 token（<C7 阈值）。
- 切片后语言配比：cpp 33.3% / java 26.7% / go 20.0% / rust 20.0%。

### 8.3 耗时

- 全量代码清洗（4 进程，610.3M tok）：**315.6 s**；英文 replay 切片+清洗 **244.4 s**、new_foreign_en **148.8 s**（后两者并行，三任务 12:58→13:03 CST 共约 5.3 分钟）；代码切片+manifest+QA 另 ~10 s。
- 审计抽样/特征/哈希重叠另计（哈希重叠 11 s 哈希 + 分析）。

## 9. 校验结果

- `_extra_qa20.json` 独立重读全部 6 shard：
  - 每个 profile：`tokens_sum == manifest.train_tokens`、`docs_sum == manifest.docs`、`EOS 数 == docs`、`size == 2×tokens`、末 token=EOS、`no adjacent EOS`（最短篇 ≥200/202 token）；`all_ok = true`。
  - 合计 **310,010,091 tokens / 286,402 docs / 6 个交付 shard**（en 2 + code 4）/ `620,020,182 B`。
- 抽检 **每 profile 20 篇（共 120 篇）**，`flags` 全空（0 命中）：
  - en/replay_en：20/20 无 E1–E5 命中；平均 825 token（365–2,635）；CJK 比均值 0.0。
  - en/new_foreign_en：20/20 无命中；平均 450 token（224–748）；CJK 0.0。
  - code/cpp：20/20 无 license/test/autogen/secret/garble/huge 命中；平均 1,256 token（265–4,335）。
  - code/java：平均 1,063（211–3,477）；code/go 平均 1,457（234–7,090）；code/rust 平均 1,302（289–4,636）；flags 全空。
  - 抽检到的内容正常：如 cpp 开源库代码（P4Runtime/Ufo/ICU/Click 等风格）、java 包+import 完整类文件、go `package … import … func …`、rust `use … pub struct/fn`；英文可读教育/百科文本；无乱码/广告/测试文件。
- （抽样阶段 1,130 片段/1,130 整篇的统计见 §4–§6；审阅单在 `.cache/cpt_extra_general_audit/review_*.txt`。）

## 10. 重复/过度保留说明

- **replay_en 内部**：`dl_en` 1,833,177 篇的 1,820,382 个唯一哈希**全部**出现在 `en_edu`（`docs_in_dl=1,833,177`、`common_unique_hashes=1,820,382`、`tokens_in_dl=2,001,833,846`；`dl_en` 内部另有 12,695 组/12,795 篇重复）；即 `dl_en` 没有任何独有文档，2.0B token 属旧版重复。`en_edu` 内部亦有 381,972 个重复组 / 403,945 篇多余副本（4.18% 篇；含全部副本 785,917 篇 / 827.3M token ≈7.9% token）。→ 本交付 replay 切片只抽 `en_edu`，并做文档哈希去重（仅跳过 38 篇）。
- **new_foreign_en**：全量 1,472,622 篇 0 重复组；与 replay_en 全量（dl_en+en_edu）**重叠 0 篇 / 0 token**；与 dl_en、en_edu 分别 0。
- **与已有 wiki/mnbvc/code 的重复**：未做全量去重（按任务“可报告但不必全量”）；本轮只做了上述源内/两英文源之间的全量文档哈希。代码/英文与中文 wiki/mnbvc 跨语种重复预计极低；`extra_multilang_code` 与既有 code 桶是否重复未测（可后续用同一 hash 脚本补算）。
- **过时**：`replay_en` 含 `dl_en` 旧式书/报告文本（约 2.0B token 表面量、但内容已全在 en_edu 中）；本交付用 `en_edu` 现代表达为主。`new_foreign_en` 为 FineWeb-Edu 类现代网页。

## 11. 建议 / 局限

1. 英文桶很干净，`E4_spam_ad` 只是保守高精度规则（抽检硬广告 ~1.3%/0.5%），未做人工外网重抓，残留少量 newsletter/“Buy the book”软 CTA 属正常文本。
2. 代码 C4/C5 在 Rust/Go 上很重（17.2% / 7.9% 篇），是这批 starcoderdata 的真实污染（内嵌 `#[cfg(test)]` 单测与生成代码多）；清洗后 Rust/Go 保留量偏低，交付 150M 中已给 Go/Rust 各 30M（相当于清洗后池的 40.6% token）以纠正原池倾斜。
3. C6_secret 365 篇中多数是示例/占位凭证（`password = "password"`、`SECRET_KEY = "secretKey"` 等）与少量像真 Bearer/URL 凭据混合；为安全整篇 drop，仅 0.14% 文档损失，可接受。
4. `C7_huge`（>200k tok）仅 63 篇但占 21.95M token（3.6%），内容为数据数组/amalgamation/生成物；若后续需要保留极长文件，可改按长度上限截断而非整篇丢。
5. `new_zh` 剔除；如必须补中文，请走独立重洗流程（本轮不做）。
6. 规则未对 `extra_multilang_code` 做编译验证（无编译器，且 240k 篇跨 4 语言）；用显式特征 drop（license/test/autogen/secret）替代。

## 12. 复现（002）

```bash
cd /root/autodl-tmp/corpus-knowledge-cpt/_extra_build
# 审计抽样（可选）：本地 sample_extra.py 取样，002 本机 remote_sample.py/hash_overlap_002.py 取整篇/哈希
/root/miniconda3/bin/python -W ignore run_extra_code_002.py            # 315.6s → code_clean_full
/root/miniconda3/bin/python -W ignore run_extra_en_002.py --pool replay_en        # 244.4s
/root/miniconda3/bin/python -W ignore run_extra_en_002.py --pool new_foreign_en   # 148.8s
/root/miniconda3/bin/python -W ignore slice_code_002.py                # 代码按 50/40/30/30M 切片
/root/miniconda3/bin/python -W ignore build_extra_manifest_002.py
/root/miniconda3/bin/python -W ignore verify_extra_002.py              # 校验+QA20 → _extra_qa20.json
```

（本报告由 audit-mixed 于 2026-12-21 生成；数据在 002，本地副本 `.cache/cpt_extra_general_audit/result/`。）
