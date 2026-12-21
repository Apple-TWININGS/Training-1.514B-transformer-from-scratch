# cpt800m 混合组独立审计：code / zh_replay / mnbvc_clean2（2026-12-21）

> 审计人：audit-mixed（子代理，只读审计）
> 对象：002 `/root/autodl-tmp/corpus-knowledge-cpt/cpt800m/manifest.json` 的 `code`、`zh_replay`、`mnbvc_clean2` 三个 profile（合计采样权重 40%：120M + 80M + 120M）。
> 方式：paramiko SFTP 只读随机读 002 的 `.bin`；本地用 md5 相同的 tokenizer 解码与分析。**未修改 002 任何文件（原始数据、manifest、脚本均未动），未训练，未 git commit。**
> 本地脚本与原始样本：`.cache/cpt800m_mixed_audit/`；完整样本 JSONL：`decoded_{code,zh_replay,mnbvc_clean2}.jsonl`、`heads_*.jsonl`、`features_*.jsonl`、`summary_all.json`、`refined_summary.json`。
> 对照：`docs/data/cpt800m-sample-audit-20261221.md`（每 profile 20 条）、`docs/data/anneal-corpus-fix-20261211.md`、`docs/data/fix-verify-run-20261211.md`、`docs/data/code-clean-20261211.md`、`docs/data/quality-code-20261211.md`、`docs/data/MNBVC入库与全桶清洗-20261111.md`。

---

## 0. 结论摘要（TL;DR）

| profile | 片段数 | 最严重的问题 | 建议第一步 |
|---|---:|---|---|
| **code** | 400（4/4 shard） | ① **EOS 分隔的不是单个文件，而是多来源代码的拼接包**：片段内可检出跨文件拼接缝 **123/400（30.8%）**（`replay_code` **123/314 = 39.2%**；`new_foreign_code` 0/86）；`replay_code` 丢首行后能 `ast.parse` 仅 **7/314（2.2%）**。② `replay_code` 文档头 **34.1%** 仍是 license 块、**19.7%** 是 test 文件；片段内出现测试断言等标记 **221/400（55.2%）**。③ **002 上已有 clean 版**（`corpus-v2-full-v8ianneal-fixed2/{replay_code,new_foreign_code}/clean__part-*.bin`，815.5M + 704.0M token）但 cpt800m manifest 仍指向旧 `v8i4_replay_code_clean__part-000.bin`（1.2B）和旧 `v8h_new_foreign_code_f__*`；旧 `replay_code` 的 token id **不是 tokenizer65k 规范 id**（重编码会漂移）。 | 换源到 fixed2 clean（先试，零成本），再针对拼接做切分/丢弃；不要只做正则洗许可证。 |
| **zh_replay** | 400（4/4 shard） | ① **wiki/百科结构残留**：31.5% 片段含参考资料/外部链接/Category/thumb 等，**32.5% 的片段结尾就是 wiki 参考尾段**；表格类片段 6.8%（wikitable `\|-`/`rowspan`/`align` 原样保留）；≥30% 行为 `*` 列表的片段 17.2%。② **考试题+答案解析**（QA-like，潜在评测泄漏面）：明确答案/解析 2.8%，试卷/题型词 5.8%，合并判据 **5.2%（21/400）**；放宽到含选择题选项结构 **11.2%（45/400）**（如 `【答案】AC.解析: … 故选AC`）。③ **内容农场“名言拼贴”垃圾模板 1.0%（4 篇：27/179/340/384）**（跨文档同套句式、只换主题词）；广告/软文/导流经人工确认约 1.5–2%（自动强规则 9 条中多为“加盟球队/招商银行/招商引资”等误报）；另有 `3354`/`买球` 等注入与 2 例明显机翻腔。 | 先做尾段 wiki 清理 + 表格/列表页丢弃 + 考试题丢弃 + AI 模板/广告丢弃。 |
| **mnbvc_clean2** | 400（45/46 shard） | ① **法院判决/裁定/执行为主体的法律文书 26.0%（片段）/ 27.8%（含文档头）**，且**文档头 256 token 中 25.2% 含姓名+出生日期+住址/账号级 PII**（union 26.5%）；例如 `原告：姚圣，男，1989年1月7日出生，汉族，住重庆市綦江区`。② **清洗伪影**：**20.8%（83/400）文档的小数点被全角“。”替换**（`2837。98元`、`12。1%`、`1192。13点`）；全角 URL 4.8%；微信跟踪参数 `__biz=&mid=&sn=` 0.8%；内部 U+FFFD 3.2%；`？`乱码 2.5%；文件头 markdown `### 标题` 12%。③ **乱码/伪原创/机翻候选/关键词堆砌**：强/中信号合计 7.5%（30/400，含 U+FFFD、`？`乱码、伪原创、微信参数），如 `质地搜检…分娩班组…`、`未熟再行冷…`、`能沦为御主…`（rep20=0.57）、茶叶文关键词堆砌、网文里插 `KAPS-Paper-2-real-questions`。④ 专利 2.2%；≤100 token 极短文档 2.75%（11/400）。 | 法律文书整篇丢弃（或强制 PII 脱敏）；`。`→`.` 与全角 URL 规范化；丢弃伪原创/机翻/乱码；剥离 `###` 标题头。 |

**共性结论（1200 个片段）**：所有片段在 64k token 内都能找到 EOS，**无 EOS 缺失**；控制字符 0、NUL 0、空文档 0；未发现与本地 bench 题面逐字重合（0/1200）；`rep20>0.3` 的复读极少（code 2、zh 2、mnbvc 1）。因此问题**不是格式/边界损坏，而是内容层脏**：代码桶是“未用 clean 版的旧拼接流”，中文两桶是“网页/wikitext/考试/法务/SEO/机翻的混合池”。

- 前 20 条抽检报告（`cpt800m-sample-audit-20261221.md`）的结论在 400 条下需要修正：**code 不是“内容正常”**（拼接、license/test、非规范 token id）；**zh_replay 的“表格/列表碎片”和考试题占比被低估**；**mnbvc_clean2 并非“质量稳定”**（1/4 文档头含 PII、1/5 小数点被改）。EOS 正常、无控制符的结论得到复核确认。

---

## 1. 数据、方法与口径

### 1.1 manifest（只读核对）

- 远端 manifest：`/root/autodl-tmp/corpus-knowledge-cpt/cpt800m/manifest.json`
  - md5 `0a7667462d2f2241ff49a6cdb96ef239`，sha256 `cb1a710b89a5070e23795da2325ea1357bc7c256c2e0283e26f775ed8fd7cb42`；`corpus_version=knowledge-cpt-800m-20261221`；`eos=1`、`vocab_size=65536`、`total_train_tokens=7,310,467,648`、`total_sample_weight=800,000,000`。
  - 本地副本：`.cache/cpt800m_mixed_audit/cpt800m_manifest_copy.json`。
- tokenizer：本地 `.cache/tok/tokenizer.json` 与远端 `/root/autodl-tmp/tokenizer65k/tokenizer.json` md5 均为 `d35c190f4e43d3ce8c15b1fb470ddb77`（一致，本地解码即远端同一 tokenizer）。

| profile | 采样权重（占比） | 池 token | shard 数 | 组成（manifest） |
|---|---:|---:|---:|---|
| code | 120M（15%） | 1,500,002,429 | 4 | `replay_code/v8i4_replay_code_clean__part-000.bin` 1,200,001,525 + `new_foreign_code/v8h_new_foreign_code_f__*` 000–002（各 100M） |
| zh_replay | 80M（10%） | 351,573,423 | 4 | `new_zh/v8i2_zh_clean__new_zh_ladder-000/001`（96.98M+97.51M）+ `replay_zh/v8h_replay_zh_clean__replay_zh_clean-000/001`（100M+57.08M） |
| mnbvc_clean2 | 120M（15%） | 4,000,097,066 | 46 | `mnbvc_clean2/mnbvc2-0001.bin … 0046.bin`，实体在 `/root/autodl-tmp/corpus-v21/mnbvc_clean2/` |

> 按 0.8B 预算的遍数：code 0.080、zh_replay 0.228、mnbvc_clean2 0.030。`mnbvc_clean2` 池子是权重需求的 33 倍，**有充足冗余可整篇丢弃**；zh_replay 也有 4.4 倍冗余。

### 1.2 抽样方法（固定种子；与上一轮 20 条同口径但独立、更广）

- 每个 profile 抽 **400 个随机 EOS 片段**（不是文档）。随机种子：`code=20261221`、`zh_replay=20261222`、`mnbvc_clean2=20261223`；shard 按 `tokens` 加权（等价于在 token 流上均匀取点），shard 内 offset 均匀随机。
- 从 offset 起读，**取到下一个 EOS（含 EOS）为止，最多 4096 token**；若 4096 内没有 EOS（标签 `window_truncated_4096`），继续向后最多读到 65536 token 只为记录“到这个 EOS 还有多远”，**解码片段仍截在 4096**（与上一轮相同）。
- 同时**回溯找上一个 EOS**（最大 131072 token，本次 0 个触顶），得到该样本所在**完整文档**的 `doc_len`（含 EOS）与 `doc_start`；再取该文档**头 256 token**（`heads_*.jsonl`）用于文档级的头/许可证/测试/当事人信息判断。
  - 边界核验：抽 3 篇（code idx 3/10/7）整篇重读，`prev token == 1`、`last token == 1`、文档内部 EOS 计数 == 1，回溯边界正确。
- 解码：`tokenizers.Tokenizer.from_file`；`skip_special_tokens=True` 得到文本（EOS 单独记录）。中文/英文/代码语义证据均取自该文本；片段开头可能有 1–3 个 `U+FFFD`（随机 offset 切断多字节字符的伪影，不是语料脏），正文内部的 `U+FFFD` 才计入问题。
- 产出总量：**1200 个片段 / 1,408,634 token / 3,560,954 字符**；覆盖 code 4/4、zh_replay 4/4、mnbvc_clean2 **45/46** shard（未命中的是小片 `mnbvc2-0027.bin`，仅 8.4M token，不影响比例外推）。
  - code：314 `replay_code` + 86 `new_foreign_code`（与池子 80/20 的 token 占比一致）。
  - zh_replay：231 `new_zh` + 169 `replay_zh`（池子 token 占比 55.3%/44.7%）。
- 统计口径：下文的“命中率”= **400 个随机 token 位置片段中的命中比例**。因为 offset 是 token 流上均匀取的，这近似于**按 token 的占比**（不是按文档数占比；长文档更容易入样，20 条小样本尤其如此）。`doc_len` 类统计是“从随机 token 位置回溯到的整篇文档”的长度，按 `doc_len` 加权会把长文档放大，本文不把它当全量 token 占比。
- 误差：n=400 时 95% 置信区间半宽约 ±2pp（p≈5%）到 ±5pp（p≈50%）；1 条 ≈ 0.25pp。下文“≈”“约”均指抽样误差内。
- 自动判据 + 人工复核：每个 profile 通读了 400 条片段的 230 字预览（`review_*.txt`），并对所有告警类别抽读上下文/整段（`*_detail.txt`、`evidence_dump.txt`、`code_cjk_ctx.txt`）；正则命中做过假阳性校准（如“招商银行”“大打折扣”“延伸阅读”等已从强规则中剔除）。**存在少量误判/漏判**，量级已在表中注明。

### 1.3 一个必须先说明的 tokenizer 事实（code）

`/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/_code_clean_stats.json` 的 notes 明确写着：**旧 `replay_code` 的 token id 不是 tokenizer65k 的规范 id（BPE merges 不同，但解码文本有效）**；fixed2 clean 的重建流程第 6 步用 tokenizer65k 重新编码。
- 我们的验证：整篇解码可读（Python/Russian/中文注释都是有效文本）；但把解码文本用 tokenizer65k 重新编码与源 id 不完全相同（idx 3：7384→7382；idx 10：11039→11036；idx 7：3642→3641；idx 10 有 7599 个位置不同）。
- 含义：(a) 旧 `replay_code` 的 offset/token 位置是**源 BPE 的 token 位置**，复现请用原始 id；(b) 文本本身可读，**拼接/许可证/测试的结论不是解码伪影**（整文件级切换解出的都是另一种合法 Python）；(c) 训练前最好切到 fixed2 的规范重编码版本，避免旧 id 与新 tokenizer 的 embedding 语义/合并边界不一致。

---

## 2. 长度分布与边界

### 2.1 片段长度（随机 offset → 下一个 EOS，≤4096）

| profile | n | min | p10 | p25 | median | mean | p75 | p90 | max | 片段=4096（被截断） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 400 | 1 | 210 | 536 | 1491 | 1986.0 | 4096 | 4096 | 4096 | 102（25.5%） |
| zh_replay | 400 | 4 | 69 | 177 | 404 | 856.4 | 943 | 2297 | 4096 | 26（6.5%） |
| mnbvc_clean2 | 400 | 3 | 60 | 184 | 421 | 679.2 | 939 | 1672 | 4096 | 2（0.5%） |

### 2.2 完整文档长度（回溯到上一个 EOS）

| profile | min | p10 | p25 | median | mean | p75 | p90 | p99 | max | >4096 | >8192 | >16384 | ≤100 token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 149 | 874 | 1607 | 4016 | 5218.4 | 7381 | 11406 | 18727 | 26445 | 199（49.8%） | 86（21.5%） | 12（3.0%） | 0 |
| zh_replay | 129 | 280 | 498 | 948 | 2242.7 | 2021 | 5319 | 17648 | 23166 | 49（12.3%） | 25（6.3%） | 6（1.5%） | 0 |
| mnbvc_clean2 | 57 | 251 | 470 | 945 | 1315.2 | 1897 | 3066 | 4360 | 4827 | 11（2.8%） | 0 | 0 | **11（2.8%）** |

### 2.3 EOS / 控制字符 / 空文档

| 检查 | code | zh_replay | mnbvc_clean2 |
|---|---:|---:|---:|
| 4096 内取到 EOS | 298/400（74.5%） | 374/400（93.5%） | 398/400（99.5%） |
| 4096 内无 EOS（窗口截断） | 102（25.5%） | 26（6.5%） | 2（0.5%） |
| 65536 token 内仍无 EOS | **0** | **0** | **0** |
| 文档回溯触到 131072 上限 | 0 | 0 | 0 |
| 片段 <10 token（多为 offset 落在 EOS/句末的残余） | 2 | 3 | 7 |
| 控制字符 / NUL / 纯空白文档 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 片段开头 U+FFFD（offset 切断多字节，伪影） | 1 | 3 | 2 |
| 片段内部 U+FFFD（语料问题） | 7（1.8%） | **0** | **13（3.2%）** |
| 片段末尾非句末标点（`。！？.!?…"”」』）)】》*\|` 以外） | 188（47.0%，代码正常） | 211（52.8%） | 271（67.8%） |
| 去掉 wiki 参考尾/列表后的“正文结尾无句末标点” | — | 72（18.0%） | 258（64.5%） |

> **EOS 结论**：三个桶 EOS 边界都在、无缺失（64k 内 0 条无 EOS）；`frag_eq_1` 仅 code 1 条（随机 offset 正好落在 EOS 上），不是空文档。**但 EOS 的语义要对齐预期**：
> - code 的 EOS 不落在文件边界（多文件拼接，见 §3.1）。
> - mnbvc_clean2 的 **64.5% 文档在无句末标点处结束**（`本裁定送达后即发生法律效力`、落款“书记员 滕红红”、网页段落、句子中途…；文档头只有 6/400 以标点开头）。这说明 MnBVC 的“文档”是按段落/长度给的文本块，**不能把 `doc` 当成一篇完整文章**；但也无需为 EOS 本身打补丁，若想要完整句子需回源头重切。

---

## 3. 问题分类与命中率（按 profile）

### 3.1 code（400：replay_code 314 / new_foreign_code 86）

#### 3.1.1 严重：EOS 文档是多来源代码拼接包（P0）

- **证据（idx 3）**：`replay_code`，shard `v8i4_replay_code_clean__part-000.bin`，offset 507,344,227，`doc_start=507,340,258`，`doc_len=7384`。同一 EOS 文档开头是 XBMC 插件 `class FavouritesManager`，中段却变成 OpenStack `QuantumRestProxyV2 … def create_subnet(self, context, subnet)`（见 `evidence_dump.txt`）；整篇重读确认文档内只有 1 个 EOS、首尾均为 EOS。
- **证据（idx 10）**：同一 shard，offset 40,164,064，`doc_len=11039`。文档头是 `import unittest; from fontMath…; class MathInfoTest(unittest.TestCase)`，中段却是 `def loadStock(symbol, folder=stocksFolder…)`、`QT` 界面代码、`class SMTPManagedRelayer`、`document3Type(GeneratedsSuper)` 等 8 个不同项目/文件。
- 其他：idx 4（Canonical GPL 头 → numpy 注释 → `ProtoSpec` 测试）、idx 14（Google BSD 头 → importlib → 树莓派串口说明）、idx 23（Wavefront API → sklearn LabelEncoder → CLI 测试）、idx 3 尾部 `self.assertEqual("l0/l1/l1/"…` → 直接接 `multiprocessing.Pool` 代码等。**整文件边界处没有换行/注释，直接接上**。
- 判据（保守，片段内）：`reimport_after_def`（顶层 def/class 之后又出现顶格 import/from）、`def/class` 行无冒号或函数名带 `.`、`from __future__ import` ≥2、`Copyright` ≥2、代码行中夹入无空格标识符（如 `segment_to止损)`）；任意一条命中即计 seam。
- 结果：**seam_any = 123/400（30.8%）**；`replay_code` **123/314 = 39.2%**（该桶占 code 池 80% token）；`new_foreign_code` 0/86。
  - 细分：reimport_after_def 72、bad def/class 73、future≥2 7、Copyright≥2 2（有重叠）。
  - 这是**下界**：片段平均只覆盖 ~1986 token，而文档中位 4016；未覆盖到缝的样本也计为 0。整篇文档 seam 率应更高。
- 语法完整性：片段丢第一行后 `ast.parse` 通过 **32/400（8.0%）**：replay_code **7/314（2.2%）**、new_foreign_code **25/86（29.1%）**。`balanced_brackets` 71.5% 只是粗指标，不代表可解析。
- 结论：`replay_code` 的“文档”实际是**多个源码文件的串联包（replay 流）**，EOS 不是文件边界；这解释了大量“license 头出现在随机位置”“test 断言在片段里”“中文/俄文/日文混杂”“半截语句/标识符粘连”。**正则清 license 只是治标，必须换源/重切或整包丢弃。**

#### 3.1.2 已有 clean 版却未接入（P0，零清洗成本）

- 002 上 `/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/replay_code/clean__part-000..004.bin`（共 1,630,039,636 B ≈ **815.5M token**，`state.json`: 264,161 docs，tokenizer65k）与 `.../new_foreign_code/clean__part-000..003.bin`（≈**704.0M token**，4 shards）**存在**。
- 其清洗口径（`_code_clean_stats.json`）：① 前 30 行内 license 标记 → 剥顶部 license 块（replay 154,596 篇 / foreign 49,822 篇）；② 前 3 行 test 标记 → 整篇丢弃（replay 35,102 / foreign 67,942 篇）；③ 文件级 sha1 去重；④ <8 非空行或 <200 token 丢弃；⑤ 中段开头（首个非空行以 `)]},;:=+*&|<>?.` 开头 / 续行关键词 / 缩进 / 含 U+FFFD / 括号不平衡）丢弃（replay 72,621 篇 / 260.79M token）；⑥ tokenizer65k 重编码。
- **cpt800m manifest 没有用它们**：code 仍是旧 `v8i4_replay_code_clean__part-000.bin`（1.2B token，就是 `_code_clean_stats.json` 里 `source.shards` 的那个旧文件）与旧 `v8h_new_foreign_code_f__*` 000–002（100M×3，池子其余 4 片未纳入，属 manifest 设计）。
- 注意 fixed2 的局限：它的 test 规则只看“前 3 行”→ 对“包内中段夹着 test 文件”的拼接包只能去掉以 test 开头的包；它**没有**做拼接切分（仍继承 EOS=包）。所以换 fixed2 能一次解决 license/test-at-head/重编码/碎片，但拼接问题还在。

#### 3.1.3 其余命中（全部按片段计，人工复核）

| 类别 | 判据 | code 总 | replay_code | new_foreign_code |
|---|---|---:|---:|---:|
| license 头（文档头 256 token 内） | `Copyright/SPDX/Licensed under/Apache/MIT/GPL/BSD/All rights reserved/…` | **113（28.2%）** | 107/314（34.1%） | 6/86（7.0%） |
| license 片段中出现 | 同上，在随机片段内 | 46（11.5%） | 46/314（14.6%） | 0 |
| test 文件（文档头前 3 行/头内） | `import unittest/pytest`、`def test_`、`class Test…` | **74（18.5%）** | 62/314（19.7%） | 12/86（14.0%） |
| test 标记在片段中 | `assertEqual/assertTrue/assertRaises/def test_/class Test/unittest.TestCase/pytest/describe(/it(/expect(` 等 | **221（55.2%）** | 213/314（67.8%） | 8/86（9.3%） |
| 自动生成/迁移 | `Generated by Django`、`APIMATIC BETA`、`auto-generated`、`_pb2`、`DO NOT EDIT` 等（头 / 片段） | 头 16（4.0%）/ 片段 43（10.8%） | 12 / 42 | 4 / 1 |
| 长注释块 | 连续注释行 ≥10 / ≥20 | 48（12.0%）/ 8（2.0%） | 47 / — | 1 / — |
| 注释占比高 | `comment_char_ratio>0.2` / `>0.3` | 30（7.5%）/ 9（2.25%） | — | — |
| 中/日/俄等自然语言混入 | 片段含 CJK 行（`cjk_lines>0`） | **22（5.5%）**（replay 20、foreign 2） | 6.4% | 2.3% |
| 疑似密钥/口令 | `SECRET_KEY/password/api_key/Bearer/AKIA/sk-/ghp_/-----BEGIN PRIVATE KEY-----` 等 | **11（2.8%）** | 11 | 0 |
| 内部 URL / email / 电话 | `localhost/127.0.0.1/10.x/…` / email / 手机号 | 6（1.5%）/ 28（7.0%）/ 1* | — | — |
| 重复 | `rep20>0.3` / `rep20>0.1` / `rep_line>0.2` | 2（0.5%）/ 16（4.0%）/ 12（3.0%） | — | — |

\* 唯一的“手机号”命中是一个 11 位十六进制串（`479e6b772b7…`，误报）；28 个 email 多为源码里的作者/测试邮箱（如 `foo@example.com`），非泄漏；内部 URL 为测试里的 `https://localhost/api`、`https://127.0.0.1:8181/…`、`http://localhost:9200` 等。
- **密钥 11 条人工分类**：9 条明显是模板/测试占位（`password: "{{ password }}"`、`api_key: "<your_own_value>"`、`password='testpassword'`、`PASSWD="openstack_citest"`、`password='cassandra'`、`s3-secret-key`、`"top secret"`、`userpw`）；1 条是 AWS 变量名（`aws_secret_access_key=self.config[...]`）；**1 条像真实 Django SECRET_KEY**（idx 194：`SECRET_KEY = 'b#c8uhty#h(f_lc!z_k7r)q(pnja_xt-7ws*fjatd_szdvyd5y'`，已部分脱敏）。→ 建议统一按“含疑似密钥的文档/行”删除或替换占位，不要依赖是真是假。
- **中文/多语种自然语言（22 条，人工看全部为真实文本）**：多为注释/docstring/本地化字典/测试夹具，例如 idx 125（`"""图片纠正 :param raw_image: :return: 旋转的度数，正值为逆时针旋转…"""`）、idx 49（Django 视图 `'''主界面'''`）、idx 35（`# 滑杆控件 Scale Slider`）、idx 154（日文 `'チームID'` 本地化字典）、idx 13（俄文 docstring）、idx 238（繁简映射表）；也有被拼接粘到代码上的（idx 70 `bezier_curves.segment_to止损)`、idx 396 `export_src_并存储或导出为json文件`）。→ 若 code 桶定位为“英文代码”，可整行删 CJK/非 ASCII 注释或按文档丢（5.5%）；若保留，至少删粘连的坏行。
- **语言判定（片段 auto）**：python 357（89.3%）、markdown 8、json 8、yaml 7、matlab 7、shell 1、php 1、unknown 11（2.8%）。与既有全量统计“replay_code 99.93% Python / foreign 99.75% Python”一致（本抽样里 foreign 的 yaml/json/markdown/matlab 是“测试/配置/文档片段”被判了别类，不是语言比例翻盘）。
- **拼接过后的其它症状**（不单独计入上表）：单行里出现无空格粘连（`optimizer=opt` 接 `os.utime(...)`、`cmdstr =` 接 `CV_8UC1)`、`with RBDVolumeProxy` 接 `col_0`、`PyObjectTemporary %(()` 接 `def _uninstall_local_floatingip`），以及 `log` 文本被截断后接另一文件（idx 14 的 `assert mod.__name__ in sys. used for serial console access:`）——均为 seam。
- 无控制字符、无 NUL、无 U+FFFD 于中文之外；`bench_q_hit=0`；`answer_fmt` 2 条和 `benchmark_name` 1 条是标识符/`leetcode.com` 注释误报；`ends_not_sentence` 47% 对代码正常。

---

### 3.2 zh_replay（400：new_zh 231 / replay_zh 169）

#### 3.2.1 严重：wiki/百科结构残留（P0/P1）

- **wiki 尾段**：`has_wiki_refs_any`（参考文献/参考资料/外部链接/參考資料/Category:）**126（31.5%）**；`ref_tail`（片段末尾 400 字内有参考资料/延伸阅读/参见/注释/外部链接/Category 等）**130（32.5%）**——因为片段终止于 EOS，这基本等于“三成文档结尾是维基参考尾段”。
  - 例：idx 0（`…子金铉、金罍。\n\n参考文献`）；idx 11（`注释\n参见…参考资料\n外部链接`）；idx 18（`…\n\n袭击历史摘要\n注释\n脚注\n参考资料 * * *`）；idx 11 `旗下资产` 名单段。
- **强 wiki 标记**：`Category:` 29（7.2%）、`thumb|`/`[[ ]]`/`== 标题 ==` 等 `wiki_flag` 26（6.5%）、`md_bold` 7、`md_heading` 6；`html_attr_res` 11（2.8%）主要是 wikitable 的 `rowspan/colspan/align="center"`。
- **表格**：并集判据（wikitable 标记 / `pipe_lines≥5` / 表格数字行占比>0.3 / wikitable 属性）**27（6.8%）**；其中带 `{| class="wikitable" … |- … ||` 结构的如 idx 174（克洛泽出场表，`! scope="row"| 7 | 2–0 |- … rowspan="3"`）、idx 185（离子列表表，`{| class="wikitable"` 起头）、idx 126（日食表 `|- align=center |152||55||2779年…`）、idx 251（法国县列表，`| [https://www.insee.fr/…] || …`）、idx 329（日期表）、idx 386（Unicode 字符表 `&#xA728; | title=…`）。其中 12 条同时属于 wiki 尾段/列表。**表格片段普遍长**：27 条占 400 条总 doc_len 的约 19.6%（按 doc_len 加权；见 `token_weighted.txt`，会被长表放大，仅作量级参考）。
- **列表/名录为主体**：`*` 行占非空行 ≥30% 的片段 **69（17.2%）**（≥50% 为 39（9.8%）），如 idx 342（人名列表，23,166 token，`*杨小楼 *杨之华 …`）、idx 24（神名列表）、idx 33（院士名单）、idx 356（科学家生卒年 list）。`toc_ratio>0.3` 仅 1。
- 附：空括号 `（ ）` 24（6.0%）—— wikitext 链接/引文被抽掉后的残渣；HTML 实体 6（1.5%）；`md` 标题 6；`MsoNormal` CSS 残渣 4（1.0%）；`curly_ref` 1。**建议：对 zh_replay 套“尾段截断 + 标记行删除 + 表格/列表页整篇丢”，而不是简单按 `|` 字符删（会误伤数学/表格正文）。**

#### 3.2.2 严重：考试题 + 答案/解析（潜在评测泄漏、QA 格式）（P0）

- 强答案格式 `exam_answer`（【答案】/参考答案/正确答案/答案解析/解析：/故选/中公解析/…）**11（2.8%）**；`exam_paper`（单选/多选/判断/简答/论述/材料分析/阅读理解/高考/中考/考研/试卷/真题/模拟题/期末…）**23（5.8%）**；合并判据 `exam_answer≥1 or exam_paper≥2` **21（5.2%）**；放宽到含 `choice_opts≥2`（`A. B. C. D.`/`（ ）`）**45（11.2%）**；`kw_qa>0`（较宽）30（7.5%）；`choice_opts≥2` 32（8.0%）。
- 例：idx 58（行测比例法，`【答案】A。中公解析：…选择A选项。讲好比例故事，传递中公声音…`）、idx 129（`4.【答案】AC.解析:…故选AC`）、idx 242（地理 `5.【答案】B.解析:…`）、idx 352（`答案: 【乙构成强奸罪;…】` 法律题）、idx 202（`参考答案:B5[单选题]…`）、idx 63/177/95/134/135/181/234/283/338 等；还有试卷目录（idx 212：`…期末试卷…参考答案…中考…`）。
- 风险：这类内容**带答案**，既是 QA/指令格式又是“考试题库”面，权重只占 zh_replay（10%），但 zh_replay 里 **5–11%** 是它；对 CPT 无增益且可能带来评测泄漏/格式偏置。**建议整篇丢**（用强判据，避免丢普通含“答案”的文章）。
- 未发现与本地 `docs/bench`（610 题 3000+ 条归一化题面）逐字重合：`bench_q_hit=0/400`。**注意：只覆盖本地 bench，不能排除其他公开考试题库的重合。**

#### 3.2.3 广告 / 软文 / 垃圾内容农场 / 机翻腔 / 注入（P1）

| 类别 | 判据/命中 | 例子 |
|---|---|---|
| **AI 模板“名言拼贴”垃圾** | `ai_template` ≥2 句 **4（1.0%）**；共 94 次模板短语（27: 20、179: 11、340: 31、384: 30） | idx 27：`我们还要更加慎重的审视这个问题！杜伽尔说过这样一句名言…带着这些问题，我们来审视一下超市员工下班后协助警方抓269人…`；idx 179 `…张杰说过一句富有哲理的话…韩国消费者抱怨草莓撒金粉了…`；idx 340 `…所谓梦华录 剧情狗血，关键是…`；idx 384 `…超级宝贝JOJO…`。**同套句式、只换关键词**，是内容农场/自动生成文本 |
| 强广告/促销/导流 | `ad_strong` 自动 9（2.2%）；人工确认真广告/导流约 5 条（1.3%），其余为“加盟球队/招商银行/公交站名/招商引资/烟草广告法”等误报 | idx 154 `…汤臣倍健水飞蓟葛根丹参片也是不错的选择。相关文章：`（保健品软广）；idx 195 `扫描下图二维码 即刻报名 主题:…希腊3500年 时间:2023年6月17日…建投书局…`（扫码报名）；idx 339 `…欢迎联系我们咨询定制`；idx 345 胶原蛋白广告话术 |
| SEO/问答农场 | `seo_farm` ≥2 2（0.5%）/≥1 4（1.0%） | idx 154 `相关文章：`；idx 226 软文模板（见下“机翻”）；idx 241 `屠苏…`（正文被 SEO/名医段包住） |
| 站点导航/转载尾 | `nav_chrome` 10（2.5%），其中约 6 条是 wiki“延伸阅读/参考资料”误报；真站内导航 ~3–4 条 | idx 162 `内容转载自微信公众号:中国教育在线(ID:zgjyzx) 我和您的朋友都会感谢您的分享!`；idx 164 `文章来源于互联网:Java 读写锁 ReadWriteLock 原理与应用场景详解`；idx 335 `资料来源：{\| class="wikitable"…` |
| 关键词/文本注入 | 3 例 | idx 186（《史记·萧相国世家》段落中插入 `买球`：`语在淮阴侯事中。买球元朔五年秋…`）；idx 222 `水洗3354`（`→` 被替成 3354，7 处）；idx 139 `??C、机械运转降温类`、idx 90 `?` 等；idx 117 错别字/OCR 残渣 |
| 机翻腔（人工确认） | 约 2–4 例（0.5–1%）；`kw_mt≥3` 自动 11（2.8%）但人工抽检大多为“众所周知/被称为/提供了”等正常词误报 | idx 226（驾校，`你可以看到拉，并再次来到一个完全停止。如果其他车辆已经停在你面前的站牌，必须先停止它的身后…` 且开头是汉化的“u盘/SD卡数据恢复”软文头+正文错位）；idx 237（心肌病，`这可以让医疗保健提供者了解您的心脏功能. 该检查也可以通过超声心动图检查进行.…您的心脏病医生将帮助您确定…`） |
| 重复/复读 | `rep20>0.3` 2（0.5%）：idx 32（药品说明书复读）、idx 251（INSEE 表重复 URL 行）；`rep20>0.1` 6；`rep_sent>0.2` 4 | idx 32 `每周25mg/次…` 整段重复；idx 384 模板句复读；AI 模板跨文档重复见上 |

#### 3.2.4 其余观察

- 内容构成（auto `genre_top`，仅参考）：fiction 98、wiki 51、other 44、gov 38、edu 34、academic 33、medical 30、tech 24、finance 18、advertorial 13、exam 9、patent 4、travel 4。**“wiki”类 31.5%（按引用标记）与人工观感一致：zh_replay ≈ 中文维基/百科回放 + 教育/考试/行业文章/法律医学养生等网页的长尾。**
- 低中文/英文/纯符号片段：`cjk_ratio<0.3` 19（4.8%）——几乎全是表格/符号表（idx 126、174、185、386、280、85、228 等），无“中英混杂正文”大问题；正文一般中文率 0.76 左右（mean 0.759）。
- 敏感/风险内容：`gamble` 3（186 注入为真；306 `游戏、赌博`、343 法律条文为正常提及）；`adult` 2（误报/宗教文本）；`drug` 2（197 分类标签、332 法律）；`cult` 5（128 `法轮功` ×4、15/201/259 圣战/恐袭等百科条目）；另有历史政治/民族/宗教类内容较多（如 113 纳粹、125 丁家喜、120 孙春兰、128 法轮功、166 文革年表等）。**本轮只标注，不建议据此做安全过滤**；需要的话应另立 policy（不建议把百科中对敏感话题的正常叙述一并删）。
- 极短/空文档：`doc_len≤100` 0 条（最短 129）；片段 <12 token 4 条为随机 offset 落在句末的残余。
- 数据泄漏：无邮箱/手机号/身份证号命中；`bench_q=0`；无密钥。

---

### 3.3 mnbvc_clean2（400；45/46 shard）

#### 3.3.1 严重：法律文书 + PII（P0）

- **法律文书**：片段判据 `legal_core`（≥2 个强法律标记且含“本院认为/判决如下/裁定如下/民初/刑初/民终/审判长/审判员/人民检察院/诉讼请求/委托诉讼代理人/申请执行人/被执行人/人民法院”之一）**104（26.0%）**；文档头 256 token 判据 **111（27.8%）**；两者并集 **111（27.8%）**。类型包括民事判决（借贷、劳动、物业、交通事故、离婚、买卖）、刑事判决/减刑裁定、执行裁定、行政裁定等；文书特征：案号 `（2018）渝0110民初1014号`、`本院认为…`、`判决如下…`、`审判长/书记员…`、`二〇一七年…`、`如不服本判决…`。
- **PII**：文档头（前 256 token）命中 `pii_birth` 86（21.5%）、`pii_address` 91（22.8%）、`pii_account` 1；**头部 PII 并集 101（25.2%）**；片段内 PII 并集 33（8.2%）；前后并集 **106（26.5%）**、其中同时是法律文书的 100（25.0%）。内容级：**真实姓名 + 性别 + 出生年月日 + 民族 + 住址（到区/县）**，有些还有账号/账户存款、车牌、公司名、法定代表人、代理人姓名。
  - 例 idx 41（`mnbvc2-0013.bin`，offset 52,115,468，`doc_len=1798`）：`重庆市綦江区人民法院 民 事 判 决 书（2018）渝0110民初1014号 原告：姚圣，男，1989年1月7日出生，汉族，住重庆市綦江区。委托诉讼代理人：王良芬，女，1965年6月15日出生… 被告：何跃… 被告：何博… 被告：曾业… 被告：曾令先，女，1959年12月12日出生…`。
  - idx 17（`mnbvc2-0018.bin`，offset 9,981,439）：`原告暨被告武汉市双鹏商贸有限责任公司…法定代表人林妙娜…被告暨原告陈玉芳，女，1969年12月2日出生…`。
  - idx 136（`mnbvc2-0017.bin`，offset 94,350,543）：`第三人：黄心，女，1966年3月7日出生，汉族，住海口市美兰区…`（连续 10+ 人）。
  - idx 144/146（账号/存款：`账号为2706××××0643…存款1200元`、`工商银行13×××41账户`，部分已打码）；idx 44/240/258/292/330/335 等有内部 U+FFFD；idx 248（贩毒判决，冰毒数量）、214（强奸/抢劫）、390（非法持枪）等敏感刑事案件事实。
  - `MsoNormal`/Word CSS 残渣：idx 136 文档头 `。MsoNormal{margin-top：0cm；margin-bottom：0px}…`。
- **建议**：CPT 里**法律文书整篇丢弃**（26–28%，且 doc 长、模板句多、知识密度低、PII 风险高）；若业务必须保留，则强制走 PII 脱敏（见 §5.3 正则）并人工抽检；不要在未脱敏状态下入模。
- 文档头首字符分布显示另有 12% 以 `### 标题` 开头（见 3.3.3），以及 6/400 以标点开头（段落块）。

#### 3.3.2 严重：清洗/编码伪影（P1，可规范化）

| 伪影 | 命中（片段） | 例子 |
|---|---:|---|
| **小数点被全角“。”替换** `\d。\d` | **83（20.8%）**（共 737 处；单篇最多 156 处） | idx 17 `月均工资为2469。5元`；idx 41 `医疗费2837。98元`；idx 66 `保费收入206。39亿元，市场份额1。96%`；idx 89 `占比12。1%`；idx 149 `医疗费11285。35元`；idx 281 `90%`…；idx 294 `1192。13点`；idx 49 `0。81 AUROC→0。95` |
| 全角 URL/域名 | 19（4.8%） | idx 264 `https：//news。zol。com。cn/771/7714720。html news。zol。com。cn true 中关村在线 … report 2025`；idx 86 `https：//sspai。com/35435↩︎`；idx 148 `https：//pan。baidu。com/s/1i56s0fj 密码： rti5`；idx 94 `https：//spectrum。ieee。org/…`；idx 20 `lusongsong。com/daohang`；idx 378 网文里插 `https：//exam。testpdf。net/KAPS-Paper-2-exam-…` |
| 微信跟踪参数/文章尾巴 | 3（0.8%） | idx 26 `&mid=2247586003&idx=2&sn=8d02bcf…&chksm=fbeb291c…&scene=58&subscene=0#rd 作者 \| Beatrice Nolan译者 \| 平川…`；idx 187 `？__biz=MTQzMjE1NjQwMQ==&mid=2655794624&idx=1&sn=a18332d2…&scene=126&sessionid=…`；idx 386 `wechat_redirect2020年8月15日…` |
| 片段内部 U+FFFD | 13（3.2%） | idx 32 `驳回原���周婷…`；idx 44 `被告人梁XX、��XX`；idx 109 `《中华人民共���国著作权法》`；idx 258 `一审法院显然���于错误适用法律`；idx 292 `白延水��判员`；idx 355 `�� 地方初选` |
| `？` 乱码（标点替换/编码） | 10（2.5%） | idx 103 `慢性支气管炎急性发作？支气管扩张伴感染？急性支气管炎及肺炎等`（原应为顿号/逗号），`皮肤灼热？发红？肿胀？水泡？皮疹？瘙痒`；idx 8 `拒绝使用外墙涂料？？梢哉f，国人…`（经典乱码）；idx 192 `五？。▍^）稀土…`、`规模效应将非？？捎^`；idx 47 `？！疤熳赢斊炼ⅰ？，这是《史记》中记载的`；idx 73 `上？？萍拣^`；idx 319 `依靠规？；a和良好…`；idx 345 `总听过吧？。` |
| HTML/CSS 残留 | 1（0.2%）片段 + 文档头 1 | idx 193 `。width=500' align='center' hspace=10 vspace=10 rel='nofollow'/>而前世界首富比尔·盖茨…`；idx 136 文档头 `。MsoNormal{margin-top：0cm；margin-bottom：0px}` |
| `### 标题` markdown 头 | **48/400 文档头（12.0%）**（docs 开头三行：`### 标题\n标题\n日期` 或 `### 标题\n副标题`；片段内 0 因随机 offset 不落在头） | idx 1（`### 中埃一九七九年度贸易议定书在京签字\n1979-04-20\n…`）、7（`### 游泳和人体健康\n游泳和人体健康\n…`）、15、27、50、62、63、67… |
| 其它 | PUA 3（0.8%）；`ellipsis_multi` 37（9.2%）；全角空格 14；`MsoNormal` 见上 | — |

> 小数点与 URL 的“。”替换具有系统性（83 条中大多是 `数字。数字`、`http：//`、`。com`）。这像是清洗/规范化的副作用（把半角标点统一成全角）。**可用高精度正则无损恢复**：`(?<=\d)。(?=\d)` → `.`；`https：//`/`http：//` → `https://`/`http://`；`。com|。cn|。org|。net|。html|。htm|。php` → `.com` 等（只在 ASCII 域名/URL 上下文里替换）。**若不做这一步，模型会学到错误的数字/网址写法。**

#### 3.3.3 机翻腔 / 伪原创 / 关键词堆砌 / 广告（P1）

| 类别 | 命中 | 例子 |
|---|---:|---|
| 伪原创/同义替换乱码（强信号 `spun_terms`） | 4（1.0%），另人工再认出约 6–10 条 | idx 179（`原辅资料、包装资料和造品的质地法式实行搜检差异刻意质地搜检担任和质地监视保障两大模块：质地搜检，格与否占定合…`）；idx 310（`明显的问题是“未熟再行冷”，被相当严重不断扩大用于了。医院不得向受试患者缴纳费用国家卫计委理解《管理办法》时回应…呼吸困难用作有数成熟期技术规范的肝脏干细胞重制…`）；idx 311（`…近日公开发表了本不作的角色人设图。本不作描写的是…能沦为御主…人另设基本和原本完全相同`；`rep20=0.57` 自我复读）；idx 193（`…公开攻讦称…泯灭大年夜量电能…攻讦…` 同义词替换）；idx 203/227 等 |
| 关键词堆砌/站群垃圾 | 少量（并入 `spun`/`seo`） | idx 181（茶叶文，把搜索词塞进句子：`…或许淡然有味多钱几斤茶青出一斤白茶，在多年后，茶叶能在观音茶长什么样市场上掀起风浪滚筒式杀青机设计，来…`）；idx 320（`面试物业经理常见问题，职场书籍推荐，面试题目：好结局让你成为考场上最耀眼的明星…` 多个问句/标题拼接）；idx 378（网文正文里插入 `KAPS-Paper-2-real-questions。html…CASQ认证指南` 与网址） |
| 机翻腔（人工确认） | 约 8–12 例（2–3%）；`kw_mt≥3` 自动 9（2.2%）但多数误报 | idx 123（`的牙齿。在接下来的几个月，事实上，未来40年里，一个人我还是知道的那些日子曾马龙命运多舛的随从的一部分，我的妻子，甚至不愿意尝试解释发生了什么…`）；idx 140（`打造出“将来乡村试验区”运行交流会在融设计方案图书馆…洋脸孔、当地自主创业青年人和手匠人人聚集…被环境污染的水利枢纽重返我国Ⅰ类水规范…`）；idx 253（`中新社记者面包摄影3日，国务院联防联合控制机制…`）；idx 355（`2020年英国总统大选初选… 中国公民在行使选举权的同时，不得危害自己和他人的安全…` 错译/错词）；idx 394（中超报道 `冷螫`、`孙昌慜`、`西汉姆投出精彩因应`…）；idx 75（`用那一个滋几下就980`）、98、138、209、237 等 |
| 强广告/营销词 | `ad_strong` 17（4.2%），剔除“招商银行×2、大打折扣×2、周口招商（政府文）×1”后真广告 ≈12（3.0%） | idx 6（`防爆净化灯厂家直销-大量供应…`）、31（`来源：紫菜头网赚博客（微信/QQ号：779178376），转载请保留出处和链接！`）、84（`曲奇影视app最新版下载…追剧神器…无需实名认证…只需手机号…`）、143（`贴上投保日期…热线电话…J9九游会AG`，赌博品牌插入保险软文）、176（`一件代发…下单`）、181、297、319、331、393（汽车/轮胎/设备等产品稿） |
| SEO/导航词 | `seo_farm` 16（4.0%）（≥2: 3）；`nav_chrome` 16（4.0%）（≥2: 4）；并集强信号 22（5.5%） | idx 9（`ArchSummit最后2天倒计时，点击“阅读原文”了解更多！`）、61、64（`执行编辑：卢佳审读：郭伟伟指导：班永杰`）、254（`版权归原作者所有！…作文…转载整理…`）、282（`本文来源：至顶网安全频道`）、327（`原标题：…`） |
| 软文/企业宣传（人工，非强规则） | 约 20–40 条（5–10%） | idx 13/14/46/47/65/73/132/176/204/205/211/218/220/233/249/290/297/306/319/331/360/364/367/371/393/395/398 等（地产、净值、产品、汽车、保险、理财、企业新闻稿…）建议先做低优先级降权或人工抽检，不要一刀切 |

#### 3.3.4 其它命中

| 类别 | 命中 | 备注 |
|---|---:|---|
| 专利文本 | ≥2 个强标记 **9（2.2%）**（任何 ≥1 为 14（3.5%）） | idx 120（`UiO-66-NH2…实施例…三氟甲磺酸…`）、201（玉米油压榨装置，`一种…其特征在于…`）、224（鞋中底）、228（电池多单体）、295（鱼塘）、313（中药制备装置）、352（太阳能热水器权利要求）等。长文档、`所述/其特征在于` 模板多 → 建议丢弃或降权 |
| 极短文档 `doc_len≤100 token` | **11（2.8%）**（57–100 token；≤200 token 26（6.5%）） | idx 59（96 token，`茫电视剧收集整理`）、277（57，`交易而产生的法律关系…`）、237（75，`出现的健康问题进行答疑解惑，张教授的报告…`）、304（74，B站评论 `🤔️（不太了解其他站的流量）…`）、217（75，留学广告 `俺妈喊俺加上的广告词…`）、36（68，`。cn，即可登录…` 从 URL 中间开始）、81（77，娱乐新闻片段）、346（79，公司声明片段）等 → 多为被切碎的片段，建议丢弃或回并 |
| 重复 | `rep20>0.3` 1（0.25%，即 311 伪原创复读）；`rep_sent>0.2` 3（0.75%）；`rep_line>0.2` 0 | 法律文书模板句重复多（`本院认为`/`依照《中华人民共和国…》`），属文体特征 |
| 低中文/中英混杂 | `cjk_ratio<0.3` 2（0.5%）；`<0.6` 14（3.5%） | 多数是古文献/表格/化学式；中英混杂不是主要问题 |
| emoji/网感文字 | 5（1.2%） | idx 217（`💓…🥺`）、304（`🤔️`）等 |
| 敏感/成人/毒品/赌博词 | gamble 6（1.5%；含 143 赌博广告、395 股票资源馆）；adult 6（1.5%，多法律/文学）；drug 4（1.0%；248 贩毒、其他法律）；cult 1 | 多为刑事案件判决的正当叙述，不宜按词过滤 |
| bench 逐字重合 | **0/400**；`benchmark_name` 2 为 `Phantom Squad` 误命中 `SQuAD` | — |
| 敏感信息（隐私） | 见 §3.3.1（头部 25.2%）；另有普通网民聊天记录 idx 232（`2022。11。15 cby：爸爸，昨天我不是说周二是我最喜欢的一天吗…`，全家聊天）、情感自述 idx 274 等 | 非法律文书中的个人生活文本也有隐私风险，量小 |

- **EOS 前无句末标点**：64.5%（258/400，已剔除 wiki 参考尾/列表）——大量文书以落款“书记员 滕红红”、网页段落、句子中途告终；文档头只有 6/400 以标点开头。**结论：MnBVC clean2 的 doc 边界≈段落/长度切块，不是“完整文章”**；按文档做质量统计时不能假设文本完整。
- **总体“脏/风险”占比（mnbvc_clean2）**：法律+PII 26.5%、小数点/URL/微信参数/FFFD/`？`乱码/伪原创机翻合计（去重）约 **29%**（其中 20.8% 是小数点可修复伪影）；若把“法律整篇丢 + 伪原创/乱码丢 + 广告/SEO 丢 + 极短丢 + 专利丢”都做，预计可丢 **35–40% 文档**；因池子 4.0B、权重仅 120M（0.03 遍），仍余 ~2.5B token，**无需补池/调权**。

---

## 4. 典型证据清单（短摘录，均可按 (profile, shard, offset, token range) 复核）

> 位置均为“shard 内 token 序号”。`offset` 是片段起点；`doc_start / doc_len` 是回溯得到的整篇文档边界（含 EOS）；`abs token range` 为片段在 shard 内的 token 区间。完整原文见 `.cache/cpt800m_mixed_audit/decoded_*.jsonl`（含 `text`、`tok_flat_start`、`tok_ids_skip`）。

| # | profile | 问题 | idx | shard | offset | doc_start / doc_len | 摘录（已截短） |
|---:|---|---|---:|---|---:|---|---|
| 1 | code | 跨文件拼接 | 3 | `v8i4_replay_code_clean__part-000.bin` | 507344227 | 507340258 / 7384 | 文档头 `# -*- coding: latin-1 -*- … import xbmcgui … class FavouritesManager:`；片段中 `LOG.error(_("QuantumRestProxyV2: Unable to update remote port: " … def create_subnet(self, context, subnet):` |
| 2 | code | 跨文件拼接（test→交易→Qt…） | 10 | 同上 | 40164064 | 40154590 / 11039 | 头 `import unittest; from fontMath… class MathInfoTest(unittest.TestCase)`；后文 `def loadStock(symbol, folder=stocksFolder…)`、`class SMTPManagedRelayer…`、`class document3Type(GeneratedsSuper)` |
| 3 | code | 跨文件拼接 + 俄文 docstring | 13 | 同上 | 156114218 | 156110573 / 11406 | 头 `import theano… def sgd(cost,params,lr):`；片段 `'…': 'Этот модуль позволяет предметам хранения…'from contentstore.utils import get_modulestore… from xmodule.modulestore.tests…` |
| 4 | code | license 头（GPL） | 4 | 同上 | 116827411 | 116820834 / 8307 | 头 `# -*- Mode:Python … # Copyright (C) 2016 Canonical Ltd … GNU General Public License version 3` |
| 5 | code | license 头（Google BSD） | 14 | 同上 | 923099866 | 923092375 / 16120 | 头 `# Copyright (c) 2013 Google Inc. All rights reserved. … BSD-style license`；片段 `assert mod.__name__ in sys. used for serial console access:`（拼接） |
| 6 | code | test 文件头 | 10 | 同上 | 40164064 | — | 头 `import unittest … class MathInfoTest(unittest.TestCase)`（同 #2） |
| 7 | code | 自动生成 | 41 | `v8h_new_foreign_code_f__new_foreign_code_f-001.bin` | 8414410 | 8414044 / 780 | 头 `# Generated by Django 1.11 on 2017-05-23 18:19 … class Migration(migrations.Migration):` |
| 8 | code | 自动生成 | 64 | `…-000.bin` | 85896077 | 85896044 / 755 | 头 `This file was automatically generated by APIMATIC BETA v2.0 on 02/22/2016` |
| 9 | code | 中文 docstring/注释（正常） | 125 | `…-001.bin` | 66667588 | 66667243 / 1424 | `def caculate_rotate_angle(raw_image): """ 图片纠正 :param raw_image: :return: 旋转的度数，正值为逆时针旋转…"""` |
| 10 | code | 中文被拼到代码上 | 70 | `v8i4_replay_code_clean__part-000.bin` | 1123679713 | 1123676054 / 4511 | `curve_points = bezier_curves.segment_to止损)` |
| 11 | code | 疑似真实密钥 | 194 | 同上 | 620733424 | 620729920 / 5889 | `# SECURITY WARNING: keep the secret key used in production secret!` / `SECRET_KEY = 'b#c8u…'`（不全文复现） |
| 12 | code | 内部 URL | 141、276、349… | 同上 | — | — | `BASE_URL = 'https://localhost/api'`；`http://localhost:9200`；`https://127.0.0.1:8181/ChannelFinder` |
| 13 | zh_replay | wiki 参考尾段 | 0 | `v8h_replay_zh_clean__replay_zh_clean-000.bin` | 25461005 | 25460848 / 245 | `…子金铉、金罍。\n\n参考文献` |
| 14 | zh_replay | wiki 尾段/列表 | 11 | 同上 | 13297140 | 13295560 / 4132 | `…注释\n参见 * 上海电视台… 参考资料\n外部链接 * *` |
| 15 | zh_replay | AI 模板垃圾 | 27 | `v8i2_zh_clean__new_zh_ladder-001.bin` | 90747054 | 90746746 / 846 | `我们还要更加慎重的审视这个问题！杜伽尔说过这样一句名言…带着这些问题，我们来审视一下超市员工下班后协助警方抓269人…` |
| 16 | zh_replay | AI 模板垃圾（同套句式） | 179 / 340 / 384 | `v8i2_zh_clean__new_zh_ladder-001.bin` ×3 | 73952566 / 45885407 / 84335648 | 73952358/461；45885384/718；84335379/786 | `…张杰说过一句富有哲理的话…韩国消费者抱怨草莓撒金粉了…` / `…所谓梦华录 剧情狗血…` / `…超级宝贝JOJO…` |
| 17 | zh_replay | 考试题+答案 | 58 | ladder-001 | 36812654 | 36811975 / 963 | `…【答案】A。中公解析：…选择A选项。讲好比例故事，传递中公声音…` |
| 18 | zh_replay | 考试题+答案 | 129 | ladder-001 | 65211380 | 65210907 / 714 | `4.【答案】AC.解析:…故选AC.思路点拨:行政诉讼适用范围.5.【答案】A C D…` |
| 19 | zh_replay | 考试题（法律/常识） | 352 | `v8i2_zh_clean__new_zh_ladder-001.bin` | 29867135 | 29865815 / 1462 | `答案: 【乙构成强奸罪;对甲可以从轻或者减轻处罚;甲构成盗窃罪】…` |
| 20 | zh_replay | wikitable 片段 | 174 | `replay_zh_clean-000.bin` | 90378343 | 90377256 / 5319 | `! scope="row"\| 7 \n\| 2–0\n\|-\n! scope="row"\| 8 … rowspan="3" \|2002年6月1日 \|\| …日本札幌市札幌巨蛋` |
| 21 | zh_replay | wikitable 片段 | 185 | `replay_zh_clean-001.bin` | 16599720 | 16587211 / 17648 | `{\| class="wikitable" … \| [CrF 6 ] 2- \|\| \|\| K 2 [CrF 6 ] …` |
| 22 | zh_replay | 人名列表（23166 token） | 342 | `replay_zh_clean-001.bin` | 34361395 | 34353019 / 23166 | `*小仲\n*杨小楼\n*杨之华 … *杨振怀 …` |
| 23 | zh_replay | 养生软广 | 154 | ladder-001 | 77703568 | 77703042 / 591 | `…搭配葛根、五味子、丹参…汤臣倍健水飞蓟葛根丹参片也是不错的选择。相关文章：` |
| 24 | zh_replay | 扫码报名 | 195 | ladder-001 | 65898171 | 65897677 / 758 | `扫描下图二维码 即刻报名 主题:丝绸之路彼端的伟大文明:希腊3500年 时间:2023年6月17日…` |
| 25 | zh_replay | 公众号转载尾 | 162 | ladder-000 | 33733259 | 33732448 / 849 | `内容转载自微信公众号:中国教育在线(ID:zgjyzx) 我和您的朋友都会感谢您的分享!` |
| 26 | zh_replay | 文章来源于互联网 | 164 | ladder-000 | 87414922 | 87413832 / 1162 | `文章来源于互联网:Java 读写锁 ReadWriteLock 原理与应用场景详解` |
| 27 | zh_replay | 3354 乱码 | 222 | ladder-001 | 27629258 | 27629216 / 386 | `（1）脱脂——、水洗3354、碱蚀——、水洗3354…`（`→` 变成 3354） |
| 28 | zh_replay | 机翻腔 | 226 | ladder-000 | 50461324 | 50460725 / 1828 | `你可以看到拉，并再次来到一个完全停止。\n如果其他车辆已经停在你面前的站牌，必须先停止它的身后…易卜拉欣火车和管理团队超过800驾驶教师…` |
| 29 | zh_replay | 机翻腔 | 237 | ladder-001 | 91948664 | 91947939 / 1059 | `这可以让医疗保健提供者了解您的心脏功能. 该检查也可以通过超声心动图检查进行.…您的心脏病医生将帮助您…` |
| 30 | zh_replay | 关键词注入 | 186 | ladder-000 | 37354284 | 37353918 / 1300 | `…语在淮阴侯事中。买球元朔五年秋，衡山王当朝…`（史记段落中插入“买球”） |
| 31 | zh_replay | 重复（药品说明书） | 32 | ladder-000 | 92642840 | 92642541 / 827 | `每周25mg/次；或50mg/次…【副作用】…`（后重复出现） |
| 32 | mnbvc | 法律文书+PII | 41 | `mnbvc2-0013.bin` | 52115468 | 52115453 / 1798 | `重庆市綦江区人民法院 民 事 判 决 书（2018）渝0110民初1014号 原告：姚圣，男，1989年1月7日出生，汉族，住重庆市綦江区…` |
| 33 | mnbvc | 法律文书+PII | 17 | `mnbvc2-0018.bin` | 9981439 | 9981318 / 2098 | `…被告暨原告陈玉芳，女，1969年12月2日出生，汉族，武汉市黄陂区人，住武汉市黄陂区…` |
| 34 | mnbvc | 法律文书+PII（多人） | 136 | `mnbvc2-0017.bin` | 94350543 | 94349707 / 1289 | `第三人：黄心，女，1966年3月7日出生，汉族，住海口市美兰区。第三人：陈军领，男，1965年10月15日出生…`；文档头 `。MsoNormal{margin-top：0cm…}` |
| 35 | mnbvc | 专利 | 120 | `mnbvc2-0029.bin` | 13402038 | 13400002 / 4053 | `…将1g UiO-66-NH2和0。5g 1，3-丙烷磺内酯加入30mL甲苯…` |
| 36 | mnbvc | 专利 | 201 | `mnbvc2-0028.bin` | 36449306 | 36447071 / 3228 | `1。一种玉米油压榨装置，包括底座（1），其特征在于：…` |
| 37 | mnbvc | 厂家直销广告 | 6 | `mnbvc2-0034.bin` | 36762888 | 36762738 / 685 | `防爆净化灯厂家直销-大量供应高性价隔爆型防爆荧光灯。公司多年经营…` |
| 38 | mnbvc | 网赚博客引流 | 31 | `mnbvc2-0038.bin` | 84127371 | 84126847 / 1905 | `来源：紫菜头网赚博客（微信/QQ号：779178376），转载请保留出处和链接！` |
| 39 | mnbvc | 影视 App 推广 | 84 | `mnbvc2-0038.bin` | 11124102 | 11123899 / 453 | `曲奇影视app最新版下载是一款追剧党追剧必备…无需实名认证注册，只需要手机号就能直接…` |
| 40 | mnbvc | 赌博品牌插软文 | 143 | `mnbvc2-0038.bin` | 2457282 | 2455832 / 2216 | `…写上投保日期、投保险种、热线电话等等…J9九游会AG 展业…` |
| 41 | mnbvc | 伪原创 | 179 | `mnbvc2-0039.bin` | 39660906 | 39659640 / 1819 | `原辅资料、包装资料和造品的质地法式实行搜检差异刻意质地搜检担任和质地监视保障两大模块…` |
| 42 | mnbvc | 伪原创/机翻 | 310 | `mnbvc2-0035.bin` | 21450103 | 21449727 / 726 | `明显的问题是“未熟再行冷”，被相当严重不断扩大用于了。医院不得向受试患者缴纳费用…` |
| 43 | mnbvc | 伪原创复读 rep20=0.57 | 311 | `mnbvc2-0039.bin` | 40559103 | 40559087 / 395 | `…能沦为御主…更加被分成了红黑两大阵营…`（重复段） |
| 44 | mnbvc | 关键词堆砌 | 181 | `mnbvc2-0041.bin` | 7368836 | 7367967 / 1447 | `…多钱几斤茶青出一斤白茶…茶叶能在观音茶长什么样市场上掀起风浪滚筒式杀青机设计…` |
| 45 | mnbvc | 网文+URL 注入 | 378 | `mnbvc2-0041.bin` | 33806241 | 33805829 / 1167 | `…叶前辈忍不住https：//exam。testpdf。net/KAPS-Paper-2-exam-…` |
| 46 | mnbvc | 机翻小说 | 123 | `mnbvc2-0045.bin` | 74063490 | 74061351 / 3022 | `的牙齿。在接下来的几个月，事实上，未来40年里，一个人我还是知道的那些日子曾马龙命运多舛的随从的一部分，我的妻子…` |
| 47 | mnbvc | 机翻新闻 | 253 | `mnbvc2-0045.bin` | 72440085 | 72439984 / 543 | `中新社记者面包摄影3日，国务院联防联合控制机制就冬季疫情对策…召开了记者招待会。` |
| 48 | mnbvc | 机翻体育 | 394 | `mnbvc2-0035.bin` | 37978214 | 37977610 / 922 | `第59分钟，冷螫前场直塞，孙昌慜倒三角长传，埃里克森迎球推射…` |
| 49 | mnbvc | FFFD | 44 | `mnbvc2-0015.bin` | 33760748 | 33760529 / 830 | `2016年8月11日，临猗县公安局干警电话联系被告人梁XX、��XX…` |
| 50 | mnbvc | `？` 乱码 | 103 | `mnbvc2-0031.bin` | 5578826 | 5578767 / 1135 | `1。呼吸道感染：慢性支气管炎急性发作？支气管扩张伴感染？急性支气管炎及肺炎等…` |
| 51 | mnbvc | `？`/乱码 | 192 | `mnbvc2-0044.bin` | 33160762 | 33159551 / 2899 | `…五？。▍^）稀土等矿产资源开发监管长效机制…规模效应将非？？捎^。` |
| 52 | mnbvc | 小数点被“。”替换 | 66 | `mnbvc2-0035.bin` | 21640462 | 21639980 / 689 | `外资财产险公司原保险保费收入206。39亿元，市场份额1。96%…` |
| 53 | mnbvc | 小数点被“。”替换 | 17 | `mnbvc2-0018.bin` | 9981439 | 9981318 / 2098 | `…月均工资为2469。5元…` |
| 54 | mnbvc | 全角 URL | 264 | `mnbvc2-0039.bin` | 31623076 | 31622662 / 593 | `https：//news。zol。com。cn/771/7714720。html news。zol。com。cn true 中关村在线 … report 2025` |
| 55 | mnbvc | 微信跟踪参数 | 187 | `mnbvc2-0003.bin` | 54162954 | 54162926 / 4191 | `？__biz=MTQzMjE1NjQwMQ==&mid=2655794624&idx=1&sn=a18332d2…&scene=126&sessionid=1689839145#rd 《梦华录》的评分高得让人心慌…` |
| 56 | mnbvc | `###` 标题头（文档头；片段是正文尾） | 1 | `mnbvc2-0024.bin` | 89177986 | 89177910 / 123 | 头 256 token：`### 中埃一九七九年度贸易议定书在京签字\n1979-04-20\n中埃一九七九年度贸易议定书在京签字\n新华社北京四月十九日电…` |
| 57 | mnbvc | 极短文档 | 59 | `mnbvc2-0043.bin` | 43788391 | 43788300 / 96 | `茫电视剧收集整理`（96 token） |
| 58 | mnbvc | 极短/从 URL 中间 | 36 | `mnbvc2-0039.bin` | 76913897 | 76913876 / 68 | `。cn，即可登录“杭州市西湖区检察院一站式服务平台”，输入受理号和验证码后查询下载…`（68 token） |
| 59 | mnbvc | 聊天记录（隐私） | 232 | `mnbvc2-0006.bin` | 52690298 | 52688996 / 1692 | `科学小报告，嘉嘉非得坐在妈妈腿上 mom：哎呀，起开… 2022。11。15 cby：爸爸，昨天我不是说周二是我最喜欢的一天吗…` |

\* 证据明细（每个 idx 的精确 shard/offset/doc_start/doc_len/abs token range 与 420 字原文）见 `.cache/cpt800m_mixed_audit/evidence_dump.txt`；#10 的 offset 以 `decoded_code.jsonl` 中该 idx 的字段为准。

---

## 5. 逐 profile 的清洗/掩码规则（可落地；未在 002 执行）

### 5.0 通用约定与安全护栏

1. **操作单位**：按 `EOS=1` 切 document（uint16 → ids → `decode(skip_special_tokens=True)` → 规则 → 用同一 tokenizer65k `encode(add_special_tokens=False)` → 每篇补 1 个 EOS）。不要直接对原始 token id 做正则/替换；重编码后 token 数会变（旧 replay_code 更明显），务必重新计数、重写 shard、更新 manifest（`sizes/tokens`）并在采样器里重验 `Σtrain_tokens` 与 EOS 计数 == 文档数。
2. **CPT 里“掩码”的推荐形态**：
   - 整篇脏 → **drop（删除该文档的 EOS span）**，不要保留空 EOS 占位（`<|eos|>` 单独出现会教模型“空文档”）。
   - 部分脏 → 优先**删行/删段**后重新拼接、重新编码（保留一段连贯文本）；对不能删的 PII → **替换为中性占位**（`[姓名]`/`[身份证号]`/`[手机号]`/`[住址]`/`[链接]`）；若训练器支持 per-token loss mask，可对敏感 span 设 loss=0（保留上下文但不算损失），否则就删行。
   - 不要用“删除但留下原文边界记号”的方式（会把边界/许可证残渣教给模型）。
3. **评测泄漏**：除规则外，建议对所有保留文档做 n-gram 去重/黑名单（13-gram 或 64-token shingle）对照本地 `docs/bench` 题面/答案；本轮抽样的 1200 条未见逐字重合（`bench_q_hit=0`），但规则过滤不能替代专门的 benchmark 去泄漏检查。
4. **可审计**：每条规则输出 `(rule_id, doc_id, shard, token_start, token_end, reason)`；保存 before/after 计数；抽样复检（建议每轮 ≥200 片段，固定种子）。
5. **不要动 002 原始数据**：清理输出到新目录（例如 `cpt800m-clean-v1/`），本次只给规则。

---

### 5.1 code（按优先级）

#### P0 / C0：换源到已存在的 fixed2 clean（首选，零新清洗代码）

- 新 manifest 的 `code` shards 改为：
  - `/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/replay_code/clean__part-000..004.bin`（约 815.5M token，`state.json` 264,161 docs；或仅取前 120M 权重所需即可，但采样器是按 shard 权重随机，建议保留完整池）
  - `/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2/new_foreign_code/clean__part-000..003.bin`（约 704.0M token；cpt800m 旧版只取前 3 片，可保留口径取 000–002 或全 4 片）
- 这会同时解决：license 头（全量 204,418 篇剥除）、头-test 丢弃（103,044 篇）、中段开头丢弃、碎片丢弃、tokenizer65k 规范重编码。**仍需**对 fixed2 抽检“包内中段夹 test / 拼接 / 中文”；预计拼接仍在。
- 若必须继续用旧 shard：至少完整跑一遍上述 fixed2 脚本（`/root/repo/ops/…` 或 `_code_clean_stats.json` 对应实现），不要只用正则删 license。

#### P0 / C1：拼接检测与切分/丢弃（换 fixed2 后仍要做）

```python
import re, ast, textwrap
FUT = re.compile(r"(?m)^from __future__ import")
HDR = re.compile(r"(?m)^(?:#.*coding[:=]\s*[-\w.]+|#!|#.*python-indent)")
COPY = re.compile(r"Copyright")
TOPDEF = re.compile(r"^(?:async\s+)?(?:def|class)\s+\w+")
IMPORT = re.compile(r"^(?:import\s+\w+|from\s+[\w.]+\s+import\s+)")
BADDEF = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+")

def seam_hits(t: str):
    lines = t.split("\n"); seen_def = False; reimports = 0; bad = 0
    for l in lines:
        if TOPDEF.match(l): seen_def = True
        elif seen_def and IMPORT.match(l): reimports += 1
        if BADDEF.match(l):
            s = l.strip()
            if not (s.endswith((":", "(", ",", "\\")) or ":" in s): bad += 1
            if re.match(r"^\s*(?:async\s+)?def\s+\w+[.\[]", l): bad += 1
    return dict(reimports=reimports, future=len(FUT.findall(t)), hdr=len(HDR.findall(t)),
                copy=len(COPY.findall(t)), bad=bad,
                seam=bool(reimports or bad or len(FUT.findall(t)) >= 2 or len(COPY.findall(t)) >= 2))
```

- **推荐（最稳）**：`seam_hits(t)["seam"]` 为真的**整篇丢弃**（旧 replay_code 片段级 39.2%，按文档更高；fixed2 同样的包仍会被丢一部分）。CPT 代码权重仅 15%、池 1.5B 冗余足，丢得起。
- **更精细（若有源码级 jsonl 元数据）**：回到上游带 `repo/path` 的 jsonl（The Stack v1.2 或 starCoderData 原始 parquet）按文件重建，doc=file；不要从已拼接的 `.bin` 猜测边界。若只有 `.bin`：在 `HDR/FUT/` 第二次出现、`reimport` 点、`bad def` 行处尝试切成段，对每段 `ast.parse(textwrap.dedent(seg))`（或 `compile`）只留能解析且 ≥200 token / ≥8 非空行的段；解析不了的段丢弃。**风险**：用 `ast.parse` 丢“从函数中段开始”的合法片段会误杀（旧桶 ast 通过率仅 2–8%，不是好的留存判据）；对 fixed2（已是干净文件头）更适用。
- **风险**：`reimport`/`baddef` 会对多行 def 签名/装饰器少量误判；人工复看 124 个命中全部是真实拼接/坏语法，假阳性很低。丢弃会减少 code 池（可接受）。

#### P1 / C2：license 行删除（未换 fixed2 时必用；换后作为兜底）

```python
LIC = re.compile(r"Copyright|SPDX-License-Identifier|Licensed under|Apache License|MIT License|"
                 r"GNU (?:Lesser |Affero )?General Public License|GPL|Mozilla Public License|"
                 r"This file is part of|All rights reserved|Redistribution and use|"
                 r"WITHOUT WARRANTIES|Free Software Foundation|BSD (?:2|3)-Clause|"
                 r"This program is free software|Permission is hereby granted", re.I)
def strip_license(text):
    lines = text.split("\n"); out = []; in_block = False; dropped = 0
    for i, l in enumerate(lines):
        s = l.strip()
        # 只在头部块（首个非注释/代码前）和文件头注释块内判断；简化：前 40 行内的纯注释行 + 开头连续块
        is_head = i < 40 and (not s or s.startswith(("#", "//", "/*", "*", "--", ";;")) or s.startswith('"""') or s.startswith("'''"))
        if i < 40 and LIC.search(l) and is_head:
            in_block = True
        if in_block and (not s or s.startswith(("#", "//", "/*", "*", "--", ";;")) or i < 40 and LIC.search(l)):
            dropped += 1; continue
        if in_block and s and not s.startswith(("#", "//", "/*", "*", "--")) and not LIC.search(l):
            in_block = False
        out.append(l)
    return "\n".join(out), dropped
```
- 规则：头 40 行内命中 LIC 标记 → 删除该连续注释块（保留 shebang/coding 行可选）；纯 license 文档（删后 <8 非空行/<200 token）整篇丢。固定的 fixed2 已做过（`_code_clean_stats.json` 报告 204,418 篇剥除）。

#### P1 / C3：test / autogen / 长注释 / 碎片

```python
TEST = re.compile(r"(?m)^\s*(?:async\s+)?def\s+test_\w+|\bclass\s+Test\w*\b|"
                  r"\b(?:import|from)\s+(?:pytest|unittest|mock)\b|unittest\.TestCase|"
                  r"\b(?:assertEqual|assertTrue|assertRaises|assertIsNone|setUp|tearDown)\s*\(|"
                  r"@(?:Test|ParameterizedTest)\b|\bdescribe\s*\(|\bexpect\s*\(")
AUTO = re.compile(r"DO NOT EDIT|auto-?generated|autogenerated|Generated by|generated by|"
                  r"automatically generated|This file was generated|Code generated by|"
                  r"_pb2\.py|APIMATIC BETA|@noqa|pylint: disable")
```
- `TEST` 命中且前三行/头段为 test 文件 → 整篇丢；出现在 doc 中段（拼接包）→ 先用 C1 切分，test 段整段丢。
- `AUTO` 命中（Django migration、APIMATIC、protobuf）→ 整篇丢（低知识密度、模板味重）。
- `comment_run_max ≥ 30` 或 `comment_char_ratio > 0.5` 或 `codeish_line_ratio < 0.3` → 整篇丢；`comment_run 10–29` 可保留（或删该注释块）。
- 碎片：`n_tokens < 200` 或 `nonempty_lines < 8` → 丢。

#### P1 / C4：secrets / 内部 URL / email

```python
SECRET = re.compile(r"(?i)(?:api[_-]?key|apikey|secret[_-]?key|access[_-]?token|auth[_-]?token|"
                    r"password|passwd|pwd|SECRET_KEY)\s*[:=]\s*['\"][^'\"\n]{4,}['\"]|"
                    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|"
                    r"sk-[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|Bearer [A-Za-z0-9\-_.=]{20,}")
```
- 命中的**整行删除**或把值替换为 `"<REDACTED>"`；`all rights`、内部 IP/localhost 行（`localhost|127\.0\.0\.1|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.`）也删行（测试配置对本任务无用）。
- email：`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}` → 删行或替换 `<email>`（7% 片段含作者/测试邮箱，非全部要删，但成本低）。
- 风险：正则会把 `password = os.environ[...]` 等不含字面量的情况漏掉/把 `"{{ password }}"` 等占位也命中（无害，统一删）。

#### P2 / C5：多语种/中文、超长文档

- 若 code 定位纯英文：删含 `[\u3400-\u9fff\u3040-\u30ff\u0400-\u04ff]` 的行；CJK 行占非空行 ≥2% 的文档整篇丢（5.5% 片段，多为本地化字典/测试）。风险：会丢少量有价值的英文注释（但中文夹行多是被拼接污染的）。若不丢，至少删除“CJK 紧跟标识符/符号”的行（`segment_to止损)`、`export_src_并存储…`）。
- 极长文档（>16384 token，3%）：来自多个文件拼接，同 C1 丢/切。

#### P2 / C6：去重

```python
import hashlib
def dedupe_key(text, ids):
    return hashlib.sha1(text.encode("utf-8")[:4096] + b"|" + str(len(ids)).encode()).hexdigest()
```
- 文件级/文档级 sha1 去重（保留首次出现）；再用前 64 token 的 hash 做近重复（旧审计 replay_code 7.8% 前缀重复）。本次样本 `rep20>0.3` 0.5%，桶级重复仍建议全量跑。

**预期效果（code）**：换 fixed2 + 丢 seam 包 + 丢 auto/test/短/超长 + 删 license/secret 行，code 池可从 1.50B 降到约 0.8–1.0B token（仍 ≫ 120M 权重，0.08 遍，无需补池）；剩余文档的 license/test/seam 复检应接近 0（建议再抽 400 条验证）。

---

### 5.2 zh_replay（按优先级）

> 目标：保留“百科/文章正文”，去掉 wiki 结构与尾段、表格/名录页、考试题、垃圾模板/广告/导航、乱码注入。

#### P0 / Z1：wiki 尾段截断 + wiki 标记行删除

```python
TAIL = re.compile(r"\n\s*(?:参考资料|参考文献|參考資料|參考文獻|外部链接|外部連結|参见|參見|"
                  r"注释|註釋|脚注|參考文獻|参考书目|延伸阅读|相关条目|相关链接|另请参阅|"
                  r"外部链接|参考来源)\s*(?:\n|$)")
WIKI_LINE = re.compile(r"^\s*(?:\{\||\|\}|\|[!-]|Category:|thumb\s*\||\[\[[^\]]*\]\]\s*$|==+[^=]+==+\s*$)")
def clean_wiki_tail(text: str):
    # 从尾部往前找第一次出现 TAIL 的位置，截掉其后（仅当它在后 40%）
    best = None
    for m in TAIL.finditer(text):
        if m.start() > len(text) * 0.5:
            best = m.start()
    if best is not None:
        text = text[:best].rstrip() + "\n"
    lines = [l for l in text.split("\n") if not WIKI_LINE.match(l)]
    return "\n".join(lines)
```
- 另外删 `<ref>…</ref>`、`{{模板}}`、`{| … |}` 块（整段）；把 `'''粗体'''`/`''斜体'''`/`== 标题 ==` 去符号保留文字（标题行变 `# 标题` 或纯文本）。
- 判定：`clean_wiki_tail` 后 **<200 token 或 <8 非空行** → 整篇丢；`wiki_flag`（Category/thumb/==）且清理后剩余正文 <50% → 丢。
- 风险：TAIL 正则会误截正文中“参考资料/参见”字样的文章尾；限制“只在后 40% 且后面 ≤ 20 行”再截；保留正文中的普通“参考”词。`== 标题 ==` 可能在代码/数学正文出现（极少）。

#### P0 / Z2：表格页 / 名录列表页

```python
def is_table_heavy(text, f):   # f = 章节 3 的特征字典
    lines = [l for l in text.split("\n") if l.strip()]
    pipe = sum(1 for l in lines if l.count("|") >= 2)
    return (f["pipe_lines"] >= 5 or f["table_numeric_ratio"] > 0.3 or
            f["wikitable_style"] >= 2 or f["pipe_line_ratio"] > 0.25 or
            f["astar_ratio"] >= 0.5)
```
- `is_table_heavy` 或 `astar_ratio≥0.5`（名录、获奖名单、作品列表）→ 整篇丢。`astar_ratio 0.3–0.5` → 保留但人工抽检；纯表格/数值 / `table_numeric_ratio>0.5` 必丢。
- 只删表格行（保留正文）也可以：删除 `^\s*(?:\{\||\|\}|\||!|-{1,})` 开头的行以及 `[[File:…]]` 行。
- 风险：会把正文中含 Markdown 表/维基表的科普文章丢掉一部分（6.8% 片段）；但表格 token 占比高、CPT 知识密度低，值得。

#### P0 / Z3：考试题/答案/解析 → 整篇丢

```python
EXAM_ANS = re.compile(r"【答案】|参考答案|正确答案|答案解析|【解析】|中公解析|华图解析|标准答案|"
                      r"答案\s*[:：]|解析\s*[:：]|故选|因此选|本题选|故本题选|故答案为|答案为|【例\d")
EXAM_PAPER = re.compile(r"单选题|多选题|判断题|填空题|选择题|简答题|论述题|问答题|材料分析题|"
                        r"阅读理解|完形填空|听力理解|作文题|高考|中考|考研|公考|公务员考试|"
                        r"事业单位|教师资格|试卷|真题|模拟题|押题|冲刺卷|得分|满分|考点|练习题|"
                        r"课后习题|课后作业|作业答案|期末|期中|月考|单元测试|复习题|测试题")
def is_exam(text, f):
    return bool(EXAM_ANS.search(text)) or (len(EXAM_PAPER.findall(text)) >= 2 and f.get("choice_opts", 0) >= 2) \
           or (len(EXAM_PAPER.findall(text)) >= 3)
```
- 命中 → 整篇丢（强判据 5.2%；若更激进可加 `choice_opts≥2` 到 11.2%，但会误伤带 A/B/C/D 选项的普通文章，建议先只丢 `EXAM_ANS` 或 `EXAM_PAPER≥2 且 choice_opts≥2`，再人工抽 50 条确认）。
- 风险：纯“答案解析”型教育文章被丢（可接受）；不放过的内容不要只删“答案”两字（会鼓励模型胡编）——整篇丢更安全。

#### P1 / Z4：AI 模板垃圾（1.0%）→ 整篇丢；跨文档模板去重

```python
AI_TEMPLATE = re.compile(r"说过这样一句名言|说过一句富有哲理的话|在不经意间这样说过|"
    r"曾经提到过|这句话把我们带到了一个新的维度|带着这句话|带着这些问题|"
    r"我们还要更加慎重的审视这个问题|这启发了我接下来如何发展|"
    r"这对于我们来说有着重要的意义|世界不是劳动的艺术品吗|没有劳动就没有世界|"
    r"这句话虽然很短|但令我浮想联翩|这是不可避免的|它既有有利的一面，也有不利的一面|"
    r"到底应该如何实现|仍然代表了一定的意义|这不禁令人深思|所谓.{0,30}关键是")
```
- 命中 ≥2 处 → 整篇丢（本次 4/400）；命中 1 处且出现“所谓…需要如何处理”→ 丢。另对段落/句子做全局 hash 去重（同一模板句跨文档重复）。
- 风险：正常书评/励志文可能含“曾经说过”1 处 → 用 ≥2 个不同模板短语 + 非引号密集的条件。

#### P1 / Z5：广告/软文/SEO/导航/转载 → 整篇丢

```python
AD_STRONG = re.compile(r"优惠券|折扣|特惠|促销|抢购|秒杀|低至|立即购买|咨询热线|订购热线|客服热线|"
    r"招商加盟|诚招代理|加微信|加我微信|微信号\s*[:：]|QQ号\s*[:：]|二维码|扫一扫|扫码关注|"
    r"点击领取|点击下载|下载APP|APP下载|旗舰店|正品保证|假一赔十|包邮|特价|欢迎来电|欢迎咨询|"
    r"竭诚欢迎|光临洽谈|厂家直销|厂家供应|价格优惠|品质保证|免费领取|限时|热销|爆款|"
    r"立即咨询|在线咨询|热线电话|一件代发|批发价|清仓|免费试听|买一送一|活动价|秒杀价|"
    r"相关文章\s*[:：]|相关推荐|为你推荐|推荐阅读|热门文章|热门标签")
NAV = re.compile(r"上一篇|下一篇|相关阅读|猜你喜欢|延伸阅读|往期回顾|点击排行|阅读原文|查看原文|"
    r"来源\s*[:：]|责任编辑|编辑\s*[:：]|原标题|本文来自|本文转自|转载自|转载于|文章来源|"
    r"文章来源于|版权归|如有侵权|联系删除|扫码关注|关注公众号|长按识别|返回首页|当前位置|"
    r"网站地图|关于我们|联系我们|版权声明|免责声明|分享到|关闭窗口|内容转载自|文章来源于互联网")
def is_ad_or_nav(text):
    if AD_STRONG.search(text): return True
    if len(NAV.findall(text)) >= 2: return True
    if re.search(r"(?:微信|QQ)\s*号?\s*[:：]\s*[A-Za-z0-9_-]{5,}", text): return True
    return False
```
- 注意排除误报：`招商银行`、`大打折扣`、`折扣发给`、`加盟球队`（体育转会）不是广告；建议规则先替换/排除这些词或要求同时出现“产品/热线/咨询/优惠/二维码”等。
- `is_ad_or_nav` → 整篇丢；`扫描下图二维码…报名`、`相关文章：` 等本身已够强。
- 风险：会误伤金融/商业文章中的“折扣、加盟、招商”正常用词 → 用上面的排除表 + 人工抽检；本次人工看强规则命中里约一半是误报。

#### P1 / Z6：乱码/注入/异常符号

- `text.count("3354")` → 把 `水洗3354` 等行整行删除，或 `re.sub(r"(?<=[\u4e00-\u9fff])3354(?=[、，。])", "→", text)`（只在这类上下文替换）；命中后的行若不通顺删行。
- 关键词注入（赌博等品牌词夹在古文/正文中）：`re.search(r"(?<=[。\n])(?:买球|赌场|博彩|娱乐城|九游会|AG真人|百家乐|下注|投注)", text)` 或 `gamble` 词出现在非法律/非百科语境 → 删该句/整篇丢（本次 idx 186）。
- 其他：`！？` 连用、`？？`、`?` 夹在汉字间、HTML 属性残留、`&nbsp;` 等实体 → 删除对应行或整篇丢（本次量小）。
- 风险：`？` 出现在正常疑问句里很常见，只删“`？` 紧邻非标点/CJK 的异常模式”（如 `？。`、`？？`、`汉字？汉字` 且无问句语义——人工复核）。

#### P2 / Z7：机翻腔 / 低质网页 / 重复

- 机翻腔没有高精度正则；建议：(a) 把本轮人工确认的 `kw_mt` 小词表（`这可以让|会让您|您可以|请参阅|请参见|它是一个|这是一种|众所周知|被称为|被称为…`）仅作候选，人工抽检后再定；(b) 用语言模型/PPL 分数（在中文基线上）作为过滤； (c) 至少去掉明显“汉化软文模板”（如 idx 226 的 `如何停止在停车牌【详细解决方案】`）。
- 重复：`rep20>0.3` 或 `rep_sent>0.2` → 丢（本次 2+4 条）；跨文档模板去重。
- 短/空：本次无 ≤100 token；保留即可。
- 敏感话题：不按词过滤；如果要安全策略，单独审核敏感百科/政治类别。

**预期效果（zh_replay）**：wiki 尾段截断/表格丢 5–20%、考试题丢 5–11%、AI 模板 1%、广告导流 2–3%、乱码少量；合计约丢 12–25% 文档（按 token 可能更多，表格/名录页很长），zh_replay 池 351M→约 250–300M token，仍 ≫ 80M 权重（0.23 遍）。若想保持 80M 有效权重，不需要补池。

---

### 5.3 mnbvc_clean2（按优先级）

#### P0 / M1：法律文书 + PII

- **推荐**：整篇丢弃 `legal_core` 或文档头强法律标记命中的文档（≈26–28% 文档）；同时对所有保留文档做 PII 正则替换（保底）。
- 判据：
```python
LEGAL_STRONG = re.compile(r"本院认为|判决如下|裁定如下|本院于|民初|刑初|民终|刑更|行初|执恢|"
    r"审判长|审判员|人民陪审员|人民检察院|诉讼请求|委托诉讼代理人|上诉人|被上诉人|"
    r"申请执行人|被执行人|书记员|人民法院")
def is_legal(text_or_head):
    hits = set(LEGAL_STRONG.findall(text_or_head))
    return len(hits) >= 2 and bool(re.search(
        r"本院认为|判决如下|裁定如下|民初|刑初|民终|审判长|审判员|人民检察院|诉讼请求|"
        r"委托诉讼代理人|申请执行人|被执行人|人民法院", text_or_head))
```
- 抽样判据：片段 104（26.0%）/头部 111（27.8%）/并集 111（27.8%）；误伤：普通文章引用法条但无“民初/本院认为/审判长”等两项以上的不会被判为 legal。
- **若必须保留法律文本**：至少做 PII 占位替换（下面为正则骨架；对中文人名/地址建议叠加 NER 或人工抽检，正则会漏少量）：
```python
PII_SUBS = [
    (re.compile(r"((?:原告|被告|上诉人|被上诉人|申请人|被申请人|申请执行人|被执行人|第三人|罪犯|被告人|法定代表人|委托诉讼代理人|委托代理人)[：:]?\s*)[\u4e00-\u9fff·]{2,4}(?=[，,。）)\s])"), r"\1[姓名]"),
    (re.compile(r"(?:男|女)，?(?:汉族，)?\d{4}年\d{1,2}月\d{1,2}日(?:出生|生)"), "[出生日期]"),
    (re.compile(r"(?:住|户籍地|户籍所在地|现住|住所地)[：:]?[\u4e00-\u9fff0-9]{2,15}(?:省|市|区|县|镇|乡|村|街道)[^，。；\n]{0,25}"), "[住址]"),
    (re.compile(r"(?:账号|账户|开户行|开户银行|银行卡号)[为是：:\s]*[0-9A-Za-z*×X]{4,}[^，。；\n]{0,20}"), "[账号]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[手机号]"),
    (re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"), "[身份证号]"),
]
```
- **风险**：`[姓名]` 正则用“称谓后面 2–4 个汉字”会漏掉不含称谓的人名、也会把“原告公司”等误伤；法律文书中人名遍布正文（“陈玉芳辩称”），彻底脱敏很难，因此**强烈建议整篇丢 legal**。`合法`/`法律` 等普通词不触发 legal 判据。

#### P0 / M2：修复“。”替换（无损规范化，先做）

```python
text = re.sub(r"(?<=\d)。(?=\d)", ".", text)                       # 2469。5 → 2469.5
text = re.sub(r"https?：//", lambda m: m.group(0).replace("：", ":"), text)
text = re.sub(r"(?<=[A-Za-z0-9])\。(?=(?:com|cn|org|net|html|htm|php|aspx|gov|edu|info|io)\b)", ".", text)
# 还可： 0。5％ → 0.5%、1，067，000 → 1,067,000（可选）
```
- 只替换 `数字。数字`（不会动正常中文句号）；URL 修复限定在 `://`、域名后缀前。**先做这一步再做 URL/空格/重复检测**（现在很多 URL 正则因全角匹配不到）。
- 风险：极低。`数字。数字` 在中文里几乎总是小数点；合法“第1。第2”罕见（可人工看 10 条）。`。com` 可能出现在普通句尾（如“网站是××。com”同样应改成 `.com`）。

#### P1 / M3：`###` 标题头 / HTML/CSS 残渣 / 微信参数

```python
# 文档头 3 行形如: ### 标题 \n 标题(重复) \n YYYY-MM-DD
m = re.match(r"^###[ \t]+(.+)\n(?:\1\n)?(?:\d{4}-\d{2}-\d{2}\n)?", text)
if m: text = text[m.end():]
# 或只删第一行标题（保留正文）
text = re.sub(r"^###[ \t]+.+?\n", "", text)
# HTML/CSS 残渣、微信跟踪参数
text = re.sub(r"[A-Za-z0-9_\-]*MsoNormal\{[^}]*\}|[a-zA-Z-]+\s*[:：]\s*[^;{}]{1,40};?", "", text)  # 谨慎
text = re.sub(r"(?:__biz=|&mid=|&idx=|&sn=|&chksm=|&scene=|wechat_redirect)[^\s，。]{0,200}", "", text)
text = re.sub(r"\s*(?:width|height|align|style|rel|hspace|vspace|target)\s*=\s*['\"][^'\"]*['\"]\s*/?>", "", text)
```
- `###` 头只删 1–3 行（12% 文档），保留正文；`MsoNormal` 块（文档头）删除；微信参数（0.8%）删除并去掉 `wechat_redirect`；HTML 属性（idx 193）删掉该片段。

#### P1 / M4：伪原创 / 机翻腔 / 乱码 → 丢弃

```python
SPUN = re.compile(r"质地搜检|质地监视|质地保障|搜检差异|占定合|分娩班组|分娩资料|搜检担任|"
                  r"理会、留样|格与否|不足格物料|未熟再行冷|呼吸困难用作|有数成熟期|"
                  r"被相当严重不断扩大|公开发表了本不作|能沦为御主|没过于多转变|显然人另设|"
                  r"拒绝已完成|所荷权|泯灭大年夜量|攻讦")
def is_garbled(text, f):
    if f["fffd_inner"] > 0: return True
    if f["qmark_runs"] >= 2 or (f["qmark_runs"] >= 1 and SPUN.search(text)): return True
    if SPUN.search(text): return True
    if re.search(r"(?:__biz=|&chksm=|&sn=)[0-9a-f]{8,}", text): return True
    return False
```
- 命中 → 整篇丢。`fffd_inner>0` 3.2%（13 条）；`spun_terms` 1.0%（4 条）；`qmark_runs` 2.5%（10 条，其中部分正常 URL 参数如 `watch?v=`）；`url_fullwidth` 不是脏（M2 修复即可）。
- 机翻腔（人工确认 ~2–3%）：建议二阶段——先用候选词表（`这可以让|会让您|您可以|请参阅|它是一个|这是一种|众所周知|被称为|曾经的…`）抽 100 条人工标注，训练/校准一个简单打分器（PPL 或特征逻辑回归），再设阈值；本轮样本不足定阈值，**不要直接用 `kw_mt` 正则一刀切**（误报率高）。
- 风险：`spun` 词表是本次观察到的具体错词，覆盖面窄；上线后需持续抽样更新。`fffd_inner>0` 可能误伤原本就含替换符的合法 OCR 文本（3.2% 里大部分是 OCR/编码损坏，值得丢）。

#### P1 / M5：广告/SEO/导航 / 短文档 / 专利 / 重复

```python
def is_noise(text, f):
    if AD_STRONG.search(text) and not re.search(r"招商银行|大打折扣|招商局|招商引资", text): return True
    if f["seo_farm"] >= 2 or f["nav_chrome"] >= 2: return True
    if f["doc_short_le100"]: return True
    if f.get("patent_distinct", 0) >= 2: return True
    if f["rep20"] > 0.3 or f["rep_sent"] > 0.2: return True
    return False
```
- 短文档（≤100 token，2.8%）→ 丢（多为从 URL/句子中间切出的碎片，如 idx 36/59/277）；200 token 以下可按 2–3% 保守处理。
- 专利（≥2 强标记，2.2% 文档）→ 丢或降权（`所述/其特征在于` 模板）。
- 广告/SEO 规则沿用 §5.2 的 `AD_STRONG/NAV`（排除银行/招商局等）；`seo_farm` 的“多少钱/哪家好/最新版/免费下载”等词在普通文章也常见，要求 ≥2 或配合 URL/电话/微信。
- 软文/企业宣传稿（人工 5–10%）规则难分；建议只在需要时用低优先级降权，或人工抽检一批（`advertorial` 词：`公司/产品/厂家/我司/本公司/欢迎咨询/选择我们/品质/服务` 与营销句同现）。

#### P2 / M6：EOS 边界与尾部

- 不建议给 EOS 打补丁：64.5% 文档结尾非句末标点是 MnBVC 的文本块特征（文书落款、网页段落、标题/表格结束）。如必须只保留“句子完整”的文档：仅丢“末字为汉字/字母且最后 200 字无任何句末标点且无落款/列表特征”的（量约 30–50%，会大幅缩小池子；mnbvc 池 4B 足够，可按需做）。
- 头部 6/400 以标点开头（1.5%）：可丢；代码片段 `lstrip` 不要做（会改变原文）。

**预期效果（mnbvc_clean2）**：legal 整篇丢 26–28%（PII 一并解决）；M2 修复 20.8% 的“。”；伪原创/乱码/FFFD 丢 ~7%；短文档 2.8%；广告/SEO ~5%；专利 2.2%；合计丢约 40% 文档 → 池 4.0B → 约 2.4B token，仍远大于 120M 权重（0.03 遍）。若只做 P0（legal 丢 + 小数点/URL 修复），已能消除最严重的隐私与格式风险。

---

## 6. 汇总优先级（建议交给 lead/清洗实现）

| 优先级 | profile | 动作 | 预期移除/修复 | 主要风险/备注 |
|---|---|---|---|---|
| **P0** | code | 换 manifest 到 `fixed2/{replay_code,new_foreign_code}/clean__part-*.bin`；或对旧桶重跑 fixed2 同款清洗+tokenizer65k 重编码 | license 头、头-test、碎片、规范 token id | fixed2 仍有拼接；需复检 |
| **P0** | code | seam 文档丢/切（C1）+ test/autogen/长注释/碎片 | 30.8% 片段 seam；19.7% replay 头-test；4% autogen | 换源后仍要；`ast.parse` 仅作辅助 |
| **P0** | zh_replay | wiki 尾段截断 + wiki 标记行删 + 表格/名录页丢（Z1/Z2） | 31.5% 含 wiki 引用；6.8% 表格；17.2% 列表为主 | 会丢一些科普表格文；可接受 |
| **P0** | zh_replay | 考试题+答案/解析整篇丢（Z3） | ~5.2%（强）/11.2%（宽） | 不放宽时更安全；人工抽 50 条 |
| **P0** | mnbvc_clean2 | legal 整篇丢 或 强制 PII 脱敏（M1） | 26–28% 文书；头部 25.2% PII | 若保留必须脱敏+人工抽检 |
| **P1** | mnbvc_clean2 | `。`→`.`、全角 URL、微信参数、`###` 头（M2/M3） | 20.8% 小数、4.8% URL、0.8% 微信、12% 头 | 正则高精度、低风险 |
| **P1** | mnbvc_clean2 | FFFD/`？`乱码/伪原创/机翻候选/广告/短文档（M4/M5） | 7.5% 乱码/伪原创；短 2.8%；广告约 3–5% | 机翻需人工校准阈值 |
| **P1** | zh_replay | AI 模板垃圾、广告/软文/导流、乱码注入（Z4/Z5/Z6） | 1.0% + 约 1.5–2% + 少量 | 自动强规则误报多，需白名单（加盟球队/招商银行/招商引资/公交站名） |
| **P1** | code | license/secret/test-in-frag/中文/超长（C2–C6） | 28.2% 头 license；2.8% 疑似密钥；5.5% 中文 | 删 secret 行不影响语法 |
| **P2** | mnbvc_clean2 | 专利丢/降权、短文档、重复（M5/M6） | 2.2% 专利；2.8% 短 | 池子冗余足 |
| **P2** | zh_replay | 机翻腔人工校准、跨文档模板去重、尾段 EOS 完整性 | 约 0.5–1% 机翻 | 需人工抽样 |
| **P2** | 全部 | 重跑 400/桶抽检（固定种子），统计 `seam/license/test/PII/wiki/exam/garble` 应≈0；更新 manifest、EOS 计数、sha256 | — | 本轮未执行任何清洗 |

---

## 7. 需人工复核的样例清单（按 profile，idx 为 400 条样本内编号）

- **code（复核重点：seam 判据边界、secrets 真假、中文行是否保留）**
  - seam：3、4、10、13、14、23、70、192、193、195、306、396、399 等（`code_seams.txt`/`evidence_dump.txt` 有上下文）
  - 疑似密钥：31、79、89、178、194、206、277、320、362、369、399（只有 194 像真实）
  - 中文/多语种：5、13、35、49、54、70、91、100、106、125、148、154、166、238、251、315、316、321、335、352、362、396（`code_cjk_ctx.txt`）
  - license 头：4、14、23、129、153、159、173、192……（`lic_head` 113 条；`lic_frag` 46 条）
  - test 头：10、11、14、44、53、54、62、76、84、91……（`test_head` 74 条）
- **zh_replay（复核重点：考试题宽口径、广告误报、AI 模板、机翻腔）**
  - 考试/答案（强）：58、63、95、129、177、181、202、212、242、283、352（另 134/135/234/338/399 为习题片段）
  - AI 模板：27、179、340、384
  - 广告/软文/导流：154、162、164、195、272、294、339、345；导航/转载：9、61、64、254、282、327
  - 表格/列表：24、25、59、85、99、121、126、160、161、174、185、192、230、251、280、287、329、335、354、358、386；名录：33、342、356
  - 乱码/注入：222（3354）、186（买球）、117（OCR 残渣）、139
  - 机翻腔：226、237（另 237 同类的医疗译文 291 等）
  - 敏感（不作过滤建议）：120、125、128、166、186
  - 重复：32、251、384
- **mnbvc_clean2（复核重点：legal 判据、PII 脱敏粒度、伪原创/机翻判定、广告软文）**
  - 法律/PII：5、10、17、19、32、41、43、44、48、56、57、60、76、77、88、91、95、99、100、102、107、109、111、112、115、117、118、119、122、124、129、130、134、135、136、144、146、147、149、156、157、160、161、164、165、166、167、168、169、170、171、174、175、177、186、188、197、198、208、210、212、213、214、222、225、229、235、236、239、240、241、244、248、258、260、292、296、301、303、307、308、314、317、323、326、329、330、335、338、348、351、358、362、366、369、372、375、376、381、382、385、390、397（共 104 片段/111 头部，见 §3.3.1）
  - 伪原创/机翻/乱码：179、310、311、193、181、320、378、123、140、253、355、394、75、98、138、209、8、47、73、103、192、319、44、240、258、292、330、335、355
  - 广告/营销：6、31、84、143、176、181、297、319、331、393、13、14、46、47、65、73、132、204、205、211、218、233、249、290、306、360、364、367、371、395、398
  - 极短：36、59、81、217、219、237、277、287、304、340、346
  - 专利：28、120、121、201、224、228、295、313、352
  - 敏感/隐私（除法律）：232（家庭聊天）、274（情感自述）、304（B站评论）、214/248（刑事案件事实）
  - 微信参数/URL 伪影：26、187、386、20、264、86、94、148、298、378、388
- **抽样统计复核**：`summary_all.json`（原始特征）、`refined_summary.json`（校准后的规则命中）、`token_weighted.txt`、`final_numbers.txt`、`zh_detail.txt`、`mnbvc_detail.txt`、`evidence_dump.txt`、`bench_hits.txt`。

---

## 8. 局限与复现

### 8.1 局限

1. 每个 profile 400 个**随机 offset 片段**，不是 400 篇完整文档；对 `doc_len` 方向有长度偏置。命中率是“token 位置落入此类文档的比例”的近似（≈ token 占比），**不是文档数占比**；两者在短文档/长文档上会差几倍（见 `doc_len` 项）。
2. 片段最多解码 4096 token：对 >4096 token 的文档（code 49.8%、zh 12.3%、mnbvc 2.8%）只看了前缀；doc 后半段的问题会被低估。
3. 自动分类器（genre/语言/机翻）是启发式的；机翻/伪原创的“人工确认”数来自抽读，不做全量推断。正则已剔除明显假阳性，但仍有少量残留。
4. benchmark 泄漏只对照了本地 `docs/bench` 的题面（3079 条归一化 pattern）；不覆盖其他公开题库，也不能发现答案被改写的情况。
5. `mnbvc_clean2` 有一个小 shard（`mnbvc2-0027.bin`，8.4M token，占池 0.2%）未被抽中；其余 45/46 覆盖。
6. 没有核验 fixed2 clean 文件本身的内容质量（只核了文件存在、state.json、统计 JSON）；换源前建议对 fixed2 再抽 200 条确认。
7. 本轮**只审计、只给规则**，没有执行任何清洗/掩码/训练/commit。

### 8.2 复现命令（本地 PowerShell；`.cache/cpt800m_mixed_audit/`）

```powershell
# 1) 只读采样（SFTP 随机读 002；400/桶；固定种子；不写 002）
python .cache/cpt800m_mixed_audit/sample_mixed.py --workers 8
# 2) 取每篇文档头 256 token（文档级标志）
python .cache/cpt800m_mixed_audit/fetch_heads.py
# 3) 本地解码
python .cache/cpt800m_mixed_audit/decode_all.py
# 4) 特征 + 汇总（features_*.jsonl / summary_all.json）
python .cache/cpt800m_mixed_audit/analyze_mixed.py
# 5) 校准后的规则命中（refined_summary.json）
python .cache/cpt800m_mixed_audit/refine_metrics.py
# 6) 证据/细节
python .cache/cpt800m_mixed_audit/make_review.py
python .cache/cpt800m_mixed_audit/probe_zh_detail.py
python .cache/cpt800m_mixed_audit/probe_mnbvc_detail.py
python .cache/cpt800m_mixed_audit/make_evidence.py
python .cache/cpt800m_mixed_audit/final_numbers.py
```

- 只读保证：采样只走 `sftp.open(..., "rb")` 的 `seek/read`；没有写 002 的任何路径；未执行训练/评测/修改 manifest。
- 文件清单（`.cache/cpt800m_mixed_audit/`）：`sample_mixed.py`（采样）、`fetch_heads.py`、`decode_all.py`、`audit_lib.py`（特征/规则）、`analyze_mixed.py`、`refine_metrics.py`、`make_review.py`、`probe_*.py`、`make_evidence.py`、`final_numbers.py`、`token_weighted.py`；数据：`samples_*.jsonl`、`tokens_*.npz`、`decoded_*.jsonl`、`heads_*.jsonl`、`features_*.jsonl`、`review_*.txt`、`summary_all.json`、`refined_summary.json`、`cpt800m_manifest_copy.json`、`evidence_dump.txt`、`*_detail.txt`、`code_seams.txt`、`code_cjk_ctx.txt`。

### 8.3 建议的后续验收（清洗后）

- 同种子重抽 400/桶：`seam/license_head/test_head/autogen/cjk_lines`（code）、`wiki_ref_tail/wiki_flag/table_union/exam/exam_wide/ai_template/ad_strong`（zh_replay）、`legal_union/pii_head/pii_union/fullstop_decimal/url_fullwidth/wechat_params/fffd_inner/qmark_runs/spun/qmark/doc_short_le100`（mnbvc）应接近 0（剩余仅正常语境）。
- 结构验收：EOS 数 == 文档数；`size//2 == tokens`；`manifest` 各 profile `train_tokens` 重算一致；`Σsample_weight` 不变（800M，本审计不动权重）。
- 安全验收：`secret` 命中 = 0（或全部为占位）；`pii_birth/pii_address/pii_account` 在保留文本中 = 0；`bench_q_hit` = 0。

---

*本报告只做审计并给出规则；所有规则均未在 002 上执行。*
