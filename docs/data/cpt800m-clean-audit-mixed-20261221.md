# cpt800m_clean 第二轮独立复核：code / mnbvc（2026-12-21）

> 审计人：audit-mixed（子代理，只读复核）
> 对象：002 `/root/autodl-tmp/corpus-knowledge-cpt/cpt800m_clean/manifest.json` 的 **code**（`fixed2/new_foreign_code` clean，4 shard，120M 权重）与 **mnbvc**（`fixed2/new_zh_mnbvc` clean，22 shard，200M 权重）。只审这两个 profile（其余 wiki/subject/edu/k12 不在本次范围）。
> 方式：paramiko SFTP 只读随机读 002；本地 tokenizer 解码（md5 与远端一致）；**未修改 002 任何数据、未训练、未 commit**。
> 本地脚本与样本：`.cache/cpt800m_clean_mixed_audit/`（完整片段/整篇文档/头 256 token/特征/校准命中均落盘）。
> 背景对照：`docs/data/cpt800m-audit-mixed-20261221.md`（第一轮 raw 审计，本报告为第二轮）、`docs/data/cpt800m-clean-20261221.md`（清洗记录）、`docs/data/cpt800m-audit-knowledge-20261221.md`、`docs/data/code-clean-20261211.md`、`docs/data/MNBVC入库与全桶清洗-20261111.md`。

---

## 0. 一句话结论

| profile | 抽样 | 第一轮最严重的问题是否已解决 | 清洗后仍残留的最严重问题 | 是否还值得保留 |
|---|---:|---|---|---|
| **code** | 400 片段 / 400 篇整篇 | ✅ **跨文件拼接已消失**（自动 seam 19 条人工复核 **0 条真拼接**；文档头 0 例异常开头）；✅ license 头 28.2%→**~1%**；✅ 头-test 18.5%→**7.5%**。 | ① **test 文件残留 7.25%（29/400）**（fixed2 的 test 规则只看前 3 行，`class TestMeta(TestCase)` 在第 6 行等漏网）；② **autogen 生成文件 ~2.75%（11/400；自动 14 篇）**（protobuf/TensorFlow/Django migration/Swagger）；③ **secret 5 篇（1.25%），其中 2 篇像真实凭证**（Django `SECRET_KEY`、阿里云 `accessKey=LTAIdl7g…`）；④ 自然语言 3.0%（中/日/韩/俄注释或字符串）；⑤ 语法损坏 ~2.25%（9 篇）；⑥ license 残留 ~1%（GPL 正文留在 docstring）。 | **值得保留（推荐）**：结构最干净的一桶；再跑一遍 P1 规则（丢 test/生成/坏文件/剥 license/掩 secret，合计约丢 12–14% 文档）即可；15% 权重与 0.17 遍不必动。 |
| **mnbvc** | 400 片段 / 400 篇整篇 | ✅ **法院文书/PII 基本清零**：400 篇中 `人民法院/判决书/裁定书/民初/刑初/审判员/书记员/原告/被告/本院认为/诉讼请求` 等命中全为 **0**（词表逐项扫描）；严格 PII 正则 **0 篇确证**（`身份证号` 字样仅出现在考试须知，无号码）。 | ① **伪原创/同义词替换改写 ~5.5%（22/400 人工确认；自动词表 30 篇 7.5%）**：`然则/欠款/缘故原由/一泰半/门生/科场/内亲了一口…`；② **硬广告/导流 7.0%（28/400）**、SEO 农场 ≥2 词 4.8%（19/400）、软文/PR（genre advertorial）9.0%；③ **1 篇 AI 内容农场模板文，24,070 token（占全部抽样文档 token 的 4.41%！）**，846 次模板句；④ **安全 P0**：1 篇（0.25%）涉未成年人性内容风险（原文讨论对幼女的“偏好/BDSM 调教”）、1 篇赌博链接农场（94）、1 篇传奇私服刷屏（149）、3 篇品牌词注入（134 `亚搏手机版APP下载`、377 `秋葵视频app下载`、180 `鸭脖手机版登录`）；⑤ **系统性格式伪影**：小数点被全角“。”替换 **31.0%（124/400）**、全角 URL **23.8%**、微信 `原文：http：//mp。weixin。qq。com/s？__biz=…&mid=…&sn=…` 跟踪串 **12.8%**；⑥ FFFD 0.5%、PUA 私用区字 1.0%、`？` 乱码 3.75%、HTML 残留（`nbsp；`、`br /`）0.5%、电话 1.25%。 | **有条件保留**：先跑第二轮规则（丢伪原创/AI 模板/硬广告/赌博/乱码/安全 P0 ≈ 丢 12–18% 文档；再做全角标点与 URL 规范化），然后可保持 25% 权重（剩 ~780–830M token，200M = 0.24–0.26 遍）；**若不做第二轮清洗，不建议原样入训，应把 mnbvc 权重降到 ≤10–15%**。 |

**共性**：两个 profile 的 EOS 都正常（400/400 篇整篇文档 `last token == EOS`、文档内部无 EOS）；控制字符/NUL 0；无空文档；`bench` 题面逐字命中 0/800；tokenizer65k 已是**规范 id**（整篇 decode→re-encode 与源 id 完全一致，抽查 code 0/1、mnbvc 0/1）。第一轮的两大 P0（code 拼接、mnbvc 法院/PII）**确实已修掉**；第二轮的残余问题主要是 **code 的 test/生成/secret 小尾巴** 和 **mnbvc 的“网页内容层”脏（伪原创/广告/模板/全角标点）**。

---

## 1. 对象、方法与口径

### 1.1 第二轮对象（只读核对）

- manifest：`/root/autodl-tmp/corpus-knowledge-cpt/cpt800m_clean/manifest.json`
  - md5 `44a23202f5e0146fb6f88dba2232ae68`，sha256 `51a2aacf79a508c719565545dcb4f54398415d7385d9168a21d8214f4785ef81`；
  - `corpus_version=knowledge-cpt-800m-clean-20261221`、`eos=1`、`vocab_size=65536`、`total_train_tokens=3,225,727,742`、`total_sample_weight=800,000,000`。
  - 本地副本：`.cache/cpt800m_clean_mixed_audit/cpt800m_clean_manifest_copy.json`。

| profile | 采样权重 | train_tokens | shard | 实际来源（readlink 核对） |
|---|---:|---:|---:|---|
| code | 120M（15%） | 704,646,228 | 4 | `…/corpus-v2-full-v8ianneal-fixed2/new_foreign_code/clean__part-000..003.bin`（200.2M + 200.2M + 200.2M + 104.1M） |
| mnbvc | 200M（25%） | 940,370,232 | 22 | `…/corpus-v2-full-v8ianneal-fixed2/new_zh_mnbvc/v8i2_mnbvc_clean__new_zh_mnbvc-000..022.bin`（无 -009；与同目录 `new_zh_mnbvc_clean/` 的 md5 完全一致） |

- tokenizer：本地 `.cache/tok/tokenizer.json` 与远端 `/root/autodl-tmp/tokenizer65k/tokenizer.json` md5 均为 `d35c190f4e43d3ce8c15b1fb470ddb77`。
- 清洗背景（只读 `_text_fix_stats.json` / `_code_clean_stats.json`）：
  - **code** = fixed2 的 `new_foreign_code` clean：从 780.97M token 清洗到 703.95M（694,620 篇；原 764,855 篇）。规则：前 30 行 license 标记→剥顶部 license 块；前 3 行 test 标记→丢整篇；sha1 文件级去重；<8 非空行或 <200 token 丢；中段开头（首非空行以 `)]},;:=+*&|<>?.` 开头 / 续行关键词 / 缩进 / U+FFFD / 括号不平衡）丢；tokenizer65k 重编码。**（注意：test 只看前 3 行，是本次漏网的直接原因。）**
  - **mnbvc** = fixed2 的 `new_zh_mnbvc`（= `new_zh_mnbvc_clean`）：v1 文本修复后再 v2 紧筛——`人民法院` / `判决书|裁定书` / `原告+被告` 整段丢（丢 115,362 篇 / 75.28M token，009 整片删、000/003/014 丢 88–100%）；赌博/彩票/棋牌等 40 词 + `bet|slot|casino` 整词再丢 16,815 篇 + 5,005 篇歧义词；最终 1,734,567 篇 / 938.64M body token（含 EOS 940.37M，22 片）。**第二轮重点就是它没覆盖到的“网页内容脏”。**

### 1.2 抽样（固定种子；第二轮独立抽样）

- 每个 profile **400 个随机 EOS 片段**（≥要求的 150；与第一轮同规模，便于对照）。种子：`code=20261224`、`mnbvc=20261225`；shard 按 `tokens` 加权、段内 offset 均匀（等价于在 token 流上均匀取点）。
- 从 offset 起读到下一个 EOS（含），最多 4096 token；若 4096 内无 EOS 只记录 `next_eos_dist`（仍截 4096 解码）；回溯上一个 EOS（cap 131072，0 条触顶）得到整篇 `doc_start/doc_len`。
- **第三遍读取：对每个样本把整篇 EOS 文档取回并解码**（`full_*.jsonl`），加每篇头 256 token（`heads_*.jsonl`）。下面的 **doc 级命中率** 都在整篇文档上算（不是片段）；`f_` 前缀是片段，`d_` 是整篇，`h_` 是头 256 token。
- 核验：整篇 decode 后 `full_text` 用 tokenizer65k 重新 encode 与源 id 完全相等（抽查 code 0/1、mnbvc 0/1：`doc_len = len(encode)+1`、`enc == ids[:-1]`、`last==1`）→ **规范 tokenizer65k id**，不再是第一轮 code 的非规范 BPE。
- 产出：**800 片段 / 800 篇整篇**；片段 545,673 token / 1,293,542 字符；整篇 1,102,114 token（code sum 555,800；mnbvc sum 546,314）。
  - code：400 片段 / 280,336 token / 849,573 字符；整篇 555,800 token，覆盖 4/4 shard（000:115、001:113、002:108、003:64）。
  - mnbvc：400 片段 / 265,337 token / 443,969 字符；整篇 546,314 token，覆盖 **19/22 shard**（未命中 003=1.15M、014=3,447、022=14,227 三个极小片，合计 <0.2% token；009 已被清洗删除）。
- 口径：命中率 = 400 个随机 token 位置片段中的比例。因为 offset 在 token 流上均匀，这**近似于全量 token 占比**（不是均匀抽文档的文档占比）；doc 长度均值 1389.5 / 1365.8 远大于全池均值（code 704.65M/694,620≈1014；mnbvc 940.37M/1,734,567≈542）正是长度偏置的结果。n=400 的 95% CI 半宽约 ±2pp（p≈5%）到 ±5pp（p≈50%）。
- 人工复核：400 条/桶的 230 字预览全部通读（`review_*.txt`），全部告警类别的原文上下文逐条抽读（`code_clean_calib.txt`、`mnbvc_clean_calib.txt`、`evidence_clean.txt`、`recalibrated*.txt`）；下文的“真/误报”是人工判读后的数字，自动命中同时给出便于复现。

---

## 2. 长度与 EOS（第二轮）

### 2.1 片段长度 vs 整篇长度（token；EOS 计入 doc_len）

| profile | 层 | n | min | p10 | p25 | median | mean | p75 | p90 | p99 | max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| code | 片段（随机 offset→下一 EOS，≤4096） | 400 | 1 | 101 | 232 | **580** | 700.8 | 1042 | 1453 | 2287 | 2835 |
| code | 整篇（上一 EOS+1 → 本 EOS） | 400 | 283 | 535 | 852 | **1357** | 1389.5 | 1874 | 2267 | 2938 | 3596 |
| mnbvc | 片段 | 400 | 1 | 47 | 144 | **387** | 663.3 | 867 | 1554 | 4096 | 4096 |
| mnbvc | 整篇 | 400 | 137 | 244 | 442 | **879** | 1365.8 | 1710 | 2901 | 6198 | 24070 |

- 整篇字符均值：code 4,246.7（中位 4,191）；mnbvc 2,283.6（中位 1,472）。
- 对照第一轮 raw：code 整篇中位 4016 → **1357**（不再把多文件拼成一个大包）；mnbvc 整篇中位 945 → 879。片段中位 code 1491→580、mnbvc 421→387。
- 长尾：code 无 >4096 文档；mnbvc >4096 有 **18（4.5%）**、>8192 有 3（0.75%）、max 24070（就是那篇 AI 模板垃圾，见 §4）。

### 2.2 EOS / 边界 / 截断 / 空文档

| 检查 | code | mnbvc |
|---|---:|---:|
| 片段在 4096 内取到 EOS | 400/400 | 395/400 |
| 4096 内无 EOS（窗口截断；保留下一步 EOS 距离） | 0 | 5（1.25%） |
| 65536 内仍无 EOS | 0 | 0 |
| 回溯 doc 触 131072 上限 | 0 | 0 |
| **整篇重读**：last token == EOS | **400/400** | **400/400** |
| 整篇文档内部 EOS 计数 >0 | 0 | 0 |
| 片段 == 1 token（offset 落在 EOS 上） | 1 | 1 |
| 片段 <10 token（offset 靠近句末残余） | 5 | 10（2.5%） |
| 整篇 ≤100 token / ≤200 token | **0 / 0** | **0 / 15（3.75%）** |
| 文档头 256 token 首非空字符为 `)]},;:=+*&\|<>?.` 或空白 | **0** | 0（但 2 篇以标点开头：51、144） |
| 片段正好从行首开始（随机 offset 命中） | 40/400（10%） | 2/400（0.5%） |
| 控制字符 / NUL（整篇） | 0 / 0 | 0 / 0 |

> **边界结论**：两桶 EOS 结构完好；code 文档都在 4096 token 内（无截断），`new_foreign_code` 的文档头干净（首字符分布 `#` 163、`i` 94、`f` 85、`"` 42、`'` 9、`_` 3、`d` 2、`c` 1、`F` 1，无异常续行/缩进）。**“片段开头在行中”是随机 offset 的采样定义，不是数据缺陷**（只 10%/0.5% 恰好落在行首）。mnbvc 无空文档、无 ≤100 token 文档（第一轮 raw 的 11 条极短文档已被换源消除），但 15 条 137–200 token 的短文档仍在。

---

## 3. code 复核（cleaned `new_foreign_code`，400 片段 / 400 整篇）

### 3.1 第一轮问题是否已解决

| 第一轮问题（raw code） | raw 命中 | clean 现状 | 结论 |
|---|---:|---|---|
| 跨文件拼接（一个 EOS 文档含多项目） | 123/400（30.8%），replay 39.2% | 自动 seam 检测 19/400 命中，**逐条人工复核全部为假阳性**（见 §3.2）；400 篇都是单文件；文档中位 1357 token | ✅ 已解决（replay_code 整桶已不用） |
| 文档头 license | 113/400（28.2%） | 头 license 5/400（1.25%）；整篇含有 license 相关字 8/400（2.0%），其中**真 license 正文只剩 3–4 篇（~1%）** | ✅ 基本解决（残留见 §3.2） |
| 头 test 文件 | 74/400（18.5%） | 头 test 30/400（7.5%）；整篇 test 38/400（9.5%）→ 人工确认 **~29/400（7.25%）真 test 文件** | ⚠ 明显下降但未清完（fixed2 test 只看前 3 行） |
| 自动生成 / 长注释 / 碎片 / 中段开头 | — | 碎片 0（doc≥283）；中段开头 0（odd head 0）；生成文件 3.5%；长注释 5.2% | 已清理碎片/开头；生成文件仍有 |
| tokenizer 非规范 id | 旧 replay_code 非规范 | 整篇 decode→re-encode 与源 id 逐 token 相等（抽查 2 篇） | ✅ 已解决 |
| 无 EOS / 空文档 | 0 | 0 | ✅ |

### 3.2 残余问题（clean code，doc 级；n=400）

| 类别 | 判据与命中（文档/400） | 人工确认 / 备注 |
|---|---|---|
| **test 文件残留（P1）** | `d_test>0` **38（9.5%）**；`h_test>0` 30（7.5%）；`f_test>0` 27（6.8%）；`d_test≥2` 29（7.25%） | 人工判读 **~29 篇（7.25%）是真 test 文件**：`unittest.TestCase`/`pytest`/`assertEqual`/`def test_*`；例 idx 20 `class TestMeta(TestCase): def testClosed…`（TestMeta 在第 6 行才出现，前 3 行是 from/import → fixed2 规则漏）；idx 231 `Tests for tif2geojson`、idx 145 pytest、idx 311 `class TestSQLAlchemyConfig(TestCase…)`。另 9 篇是误报：idx 27 `def test_connection(address,port)` 是工具函数、idx 40 `def describe`、idx 62 `TESTRUNNER_OPTIONS`、idx 74 `def test_I(I)` 示例、idx 122/151 `setup(self)`（非 unittest）、idx 162 `pytest.main` 安装器、idx 218 `def test_i2c`、idx 388 `Testsson` 邮箱。 |
| **自动生成文件（P1）** | `d_autogen` 宽 23（5.8%）→ 高精度 `AUTOGEN_TRUE` **14（3.5%）** → 人工复核后**真生成文件 11（2.75%）** | 真生成：idx 48/63 protobuf `# Generated by the protocol buffer compiler. DO NOT EDIT!`；idx 64 TensorFlow `This file is MACHINE GENERATED!`；idx 153/192/210 Django migration `# Generated by Django …`；idx 47/189/254 OpenAPI/Swagger codegen；idx 140 Cheetah；idx 146 sphinx-quickstart 自动生成的配置。误报 3 条：idx 163 是脚本里写 `# OBJ file generated by…` 字串、idx 239 是说明性 docstring、idx 376 只是 `from protos import rpc_pb2`（该文其实是 secret 文档）。其余 9 条是 `# noqa`、`# type: ignore`、`pylint: disable` 等 lint 注释（不是生成文件）。 |
| **license 残留（P1，低危）** | `d_license>0` **8（2.0%）** → 真正文 **3–4（~1%）** | 真残留：idx 225/281/324 的 GPL 正文还在模块 docstring 里（`MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License…`）；idx 315 `# Licencia: GPL (http://www.gnu.org/licenses/gpl-3.0.html)` 注释；idx 41 只是版本串 `Copyright (c) 2013 Securus Global`；idx 132/162 是 setup.py 的 `'License :: OSI Approved :: BSD License'` 分类器（无害）；idx 304 是一段“演示 copyright 正则”的脚本文本（无害）。 |
| **secret 残留（P1）** | `d_secret>0` **5（1.25%）**；`d_kw_secret>0` 2（0.5%） | **像真实凭证 2 篇**：idx 195 `SECRET_KEY = '&478os2g_…'`（Django settings，含 `# SECURITY WARNING`）；idx 376 `accessKey="LTAIdl7gmmIhfqA9"`（阿里云 OSS，`secretKey=""`）。占位/假凭证 3 篇：idx 80 `app.secret_key = 's3cr3t'`；idx 107 `mysql://steveballmer:developers@crimelab.mocrime…`（CTF 风格）；idx 116 `http://user:password@localhost:7474/db/data/`。 |
| **自然语言混入（P2）** | 整篇含 CJK/日/韩/俄 `cjk_any>0` **12（3.0%）**；≥3 行 8（2.0%） | 分布：中文 6（idx 77 `StringField(u"问题标题:")`、180 `抓取obj模块`、226 日志 `系统日志文件…丢失`、288 datetime 博客注释、301 `u'你好.png'`、355 员工管理 docstring）；日文 3（1、165、209）；韩文 1（125 `# DB를 정리하여…`）；俄文 2（216 `# сколько частей`、331 `Если не запускается.txt`）。几乎都是注释/docstring/UI 字符串或测试夹具，非乱码。 |
| **语法损坏（P1）** | 整篇 `ast.parse` 成功 **324（81.0%）**；py2 写法 64（16.0%）；parse 成功或 py2 **388（97.0%）**；剩下的 12 条里有 3 条仍是 py2 写法（idx 20 前导 0 八进制、114 `exec` 语句、196 元组参数）→ **真·损坏 ~9（2.25%）** | 真损坏例：idx 89 Python 文件里混入 PHP/JS 风格 `dbc->database_query(...)`、`(int)tourneyid`；idx 126 开头 `"""SRW Tab` 未闭合；idx 164 `IndentationError: unexpected indent`（docstring 缩进）；idx 174 裸散文行 `Print the list to file`；idx 186 三引号 docstring 未闭合（DragonPy）；idx 201 非法推导式 `[Card(rank,suit)] for suit in…`；idx 257 `while True:` 后无缩进块；idx 382 TabError；idx 107 TabError。 |
| 注释/docstring 偏多（P2，仅降权） | `comment_char_ratio>0.3` **21（5.2%）**；`comment_run≥20` 6（1.5%）；`d_prose_lines≥5` 17（4.2%） | 如 idx 225/281/324（GPL 注释就是长注释）、idx 272 的 PDE 教程 docstring。非脏，但知识密度低，可降权/保持。 |
| 重复（无误伤） | `rep20>0.3` 9（2.25%）；`rep_line>0.2` 62（15.5%）；`rep_sent>0.2` 53（13.2%） | 人工看重复的是结构化代码本身（idx 20 的 `assertEqual` 块、idx 276 `{'country': 'Great Britain', …}` 列表、idx 301 pygame 测试反复 `imageext.load…`、idx 316 namedtuple 生成的同类字段）——不是重复文档。`rep_line` 对代码太敏感（`import os` 等短行），**不要当去重判据**。 |
| 其他（不构成脏） | email 26（6.5%，作者/测试邮箱）；phone 2（0.5%，均误报：短信 API 测试号 `+17023284071`、GML id `TFO17142937971`）；HTML 标签 46（11.5%，是代码里的 HTML 模板/字符串）；`url>0` 57（14.2%，代码里的正常 URL） | — |
| seam 自动命中（假阳性 19/400） | idx 19/69/80/87/123/129/179/190/193/201/206/214/285/304/320/328/358/366/371 | 全部为合法写法：① 一个文件里多行 `from __future__ import …`（Python2 兼容常重复 2–3 行）；② 顶层函数/类之后再次 `import`（如 `try:` 内嵌 import、Django `from django.db.models import Q` 晚导入、Twisted 延迟 import）；③ IPython notebook 导出 `# <codecell>` 后 import（idx 366）；④ 讲 copyright 查找脚本的示例文本（idx 304）；⑤ 真正多文件拼接的特征（`def/class` 行无冒号、英文标识符粘连、两个 `Copyright` 块）本批 **0**。 |

**证据摘录**（均为整篇文档内容，位置 = shard 内 token；`doc_len` 含 EOS；完整上下文见 `evidence_clean.txt`）：

| # | 问题 | idx | shard | offset | doc_start / doc_len | 原文摘录 |
|---:|---|---:|---|---:|---|---|
| 1 | test 文件（漏网） | 20 | `clean__part-003.bin` | 43095732 | 43095137 / 2200 | `from couchforms.models import XFormInstance\n\n\nclass TestMeta(TestCase):\n    maxDiff = None\n    def testClosed(self): …` |
| 2 | test 文件 | 231 | `clean__part-000.bin` | 187215991 | 187215270 / 1992 | `…Tests for tif2geojson…`（docstring，不在前 3 行） |
| 3 | test 文件 | 311 | `clean__part-002.bin` | 97851574 | 97850611 / 1249 | `from unittest import TestCase … class TestSQLAlchemyConfig(TestCase, BaseDataConfigMixin): def setUp(self): self.engine = create_engine('sqlite:///:memory:')` |
| 4 | test 标记在片段 | 85 | `clean__part-002.bin` | 56756838 | 56756664 / 939 | `self.assertEqual(team['wins']['verify_win']['count'], 0)` 等 |
| 5 | license 残留在 docstring | 225 | `clean__part-001.bin` | 20834431 | 20834282 / 1323 | `"""\nMERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the\nGNU General Public License for more details.\n"""\n\nimport collections` |
| 6 | license 残留 | 281 | `clean__part-000.bin` | 65331027 | 65330761 / 2459 | `…You should have received a copy of the GNU General Public License along with this program; if not, write to the Free Software Foundati…` |
| 7 | license 残留 | 324 | `clean__part-000.bin` | 188289138 | 188288180 / 1615 | `*   This program is free software; you can redistribute it and/or modify  *   it under the terms of the GNU General Public License as published by  *   the Free Software Foundation; either version 2 of the License…` |
| 8 | GPL 链接注释 | 315 | `clean__part-003.bin` | 96516611 | 96515651 / 1691 | `# Licencia: GPL (http://www.gnu.org/licenses/gpl-3.0.html)` |
| 9 | **疑似真实 Django SECRET_KEY** | 195 | `clean__part-000.bin` | 92232861 | 92232520 / 1093 | `# SECURITY WARNING: keep the secret key used in production secret!\nSECRET_KEY = '&478os2g_…'`（不全文复现） |
| 10 | **疑似真实阿里云 AccessKeyId** | 376 | `clean__part-002.bin` | 139146410 | 139146171 / 683 | `…other="oss-cn-beijing.aliyuncs.com",accessKey="LTAIdl7gmmIhfqA9",secretKey=""…` |
| 11 | 占位/假凭证 | 80 / 107 / 116 | part-002/002/000 | 23251342 / 40572040 / 67207151 | 1980 / 1191 / 1976 | `app.secret_key = 's3cr3t'`；`engine = create_engine('mysql://steveballmer:developers@crimelab.mocrime…')`；`db_uri = 'http://user:password@localhost:7474/db/data/'` |
| 12 | 自动生成 protobuf | 48 | `clean__part-001.bin` | 54259236 | 54258485 / 2141 | `# Generated by the protocol buffer compiler.  DO NOT EDIT!\n# source: pogoprotos/enums/item_effect.proto` |
| 13 | 自动生成 TensorFlow | 64 | `clean__part-002.bin` | 145456571 | 145454188 / 2602 | `"""Python wrappers around TensorFlow ops.\n\nThis file is MACHINE GENERATED! Do not edit. …"""` |
| 14 | 自动生成 Django migration | 153 | `clean__part-001.bin` | 36552721 | 36551936 / 891 | `# Generated by Django 1.10.5 on 2018-03-10 16:20 … class Migration(migrations.Migration):` |
| 15 | 自动生成 Swagger | 254 | `clean__part-001.bin` | 115348987 | 115347774 / 1352 | `…(generated by Swagger Codegen …) # noqa: E501 … Generated by: https://github.com/swagger-api/swagger-codegen…` |
| 16 | 中文 docstring/字符串 | 77 | `clean__part-000.bin` | 41406874 | 41406686 / 709 | `title = StringField(u"问题标题:") … tags = StringField(u"为问题添加标签")` |
| 17 | 中文注释 | 180 | `clean__part-001.bin` | 63791424 | 63791398 / 2277 | `class CaptureObj(Capture):\n    """\n    抓取obj模块\n    """` |
| 18 | 日文 docstring | 165 | `clean__part-000.bin` | 190418978 | 190418962 / 1685 | `class UnconnectedPing(Packet):\n    """未接続時のサーバー情報取得要求"""` |
| 19 | 韩文注释 | 125 | `clean__part-001.bin` | 192275118 | 192273961 / 1175 | `# DB를 정리하여 루틴에 적용하는 모듈` |
| 20 | 俄文注释 | 216 | `clean__part-003.bin` | 60938732 | 60938351 / 1297 | `parser.add_argument('cnt_parts', type=int)  # сколько частей` |
| 21 | 语法损坏：PHP 混入 Python | 89 | `clean__part-000.bin` | 110264397 | 110263539 / 868 | `def get_num_teams(tournament, random_as_competitors=1):\n    q = dbc->database_query('SELECT …'.(int)tourneyid)\n    if (dbc->database_num_rows(q)) {…` |
| 22 | 语法损坏：未闭合 docstring | 126 | `clean__part-001.bin` | 177991375 | 177991102 / 340 | `# -*- coding: utf-8 -*-\n"""SRW Tab\nfrom pykern.pkdebug import pkdc, pkdp…`（`ast.parse`: unterminated triple-quoted string） |
| 23 | 语法损坏：IndentationError | 164 | `clean__part-000.bin` | 190522498 | 190522116 / 478 | `def handler500(request):\n    """\n    500 error handler.\n\n    Templates: …`（line 31 unexpected indent） |
| 24 | 语法损坏：散文行 | 174 | `clean__part-003.bin` | 84268913 | 84267169 / 2121 | `ing_dict[""] = 0\n\nPrint the list to file\nf = open("ingredients_by_frequency_cleaned.txt", "w")` |
| 25 | 语法损坏：非法推导式 | 201 | `clean__part-003.bin` | 15697459 | 15697048 / 522 | `self._cards = [Card(rank,suit)] for suit in self.suits for rank in self.ranks]` |
| 26 | 语法损坏：空 while 块 | 257 | `clean__part-000.bin` | 3059544 | 3058633 / 1031 | `while True:\n\n\n\n##----MAIN PROGRAM STARTS HERE----##\n\n\ndef main():` |
| 27 | TabError | 382 | `clean__part-000.bin` | 105918607 | 105917669 / 957 | `for i in range(len(lines)):\n        tokens = lines[i].split()\n\t# Look for the baseline run (single core)\n\tif (tokens[0] == '1' and tokens[1] == '1'):` |
| 28 | 多行 `__future__`（seam 假阳性示例） | 19 | `clean__part-…` | — | — | `from __future__ import absolute_import`、`division`、`print_function` 三行（合法 Py2 兼容写法） |
| 29 | notebook 导出（seam 假阳性） | 366 | `clean__part-003.bin` | 78390296 | 78390193 / 2938 | `# <nbformat>3.0</nbformat>\n\n# <codecell>\n\nfrom emotiv import epoc, utils, analysis…` |

### 3.3 code 是否值得保留

**值得保留（推荐）。** 理由：① 第一轮最致命的“拼接”没有了，400 篇整篇 hash 检查都是单文件；② tokenizer 规范；③ 长度/EOS 健康（无 >4096、无空文档、无控制符）；④ 残余问题以 **test（7.25%）+ autogen（2.75%）+ 语法坏（2.25%）+ license（~1%）+ secret（1.25%）** 为主，全部可以用几十行 Python 再过滤，总丢弃约 **12–14% 文档**。按 token 粗估（test 9.5%、autogen 3.5%、ast_fail 19% 含 py2、cjk 3.0%），P1 过滤后 code 池约 **0.60–0.63B token**；对 120M 权重仍 ≈0.19 遍，不需要补池/调权；15% 权重保留合理。

---

## 4. mnbvc 复核（cleaned `new_zh_mnbvc`，400 片段 / 400 整篇）

### 4.1 第一轮问题是否已解决（法院/PII 专项）

- **法院文书：0/400 确证。** 对 400 篇整篇逐词扫描：
  `人民法院 0、判决书 0、裁定书 0、民初 0、刑初 0、民终 0、审判员 0、书记员 0、公诉机关 0、原告 0、审判长 0、本院认为 0、诉讼请求 0、调解书 0`；仅 `被告` 4 篇（317/359/393/396）是正常文章用词。自动 `legal_strong` 的 4 个命中是误报：idx 4/42/111 命中 `行初`（“进行初步/进行初…”），idx 295 命中 `被执行人`（招聘公告里的“失信被执行人”）。
- **PII：0/400 确证。** 严格正则（18 位身份证/16–19 位数字/带取值身份证号/住址冒号等）3 篇命中全部是微信参数里的长 hex（idx 141/227/251），不是证件号；`出生日期` 类命中 1 篇 idx 185 是考试须知里“身份证号码和考试科目”字样（无号码）；`住*省|市|区…` 宽正则 10 篇都是“到他家里”“居住的城市”“居住遗址”等误报；`账号/银行卡` 0。唯一 PII 类是**广告/论坛里的业务电话 5 篇（1.25%）**：idx 9（`展会详询：周彬18721959001`）、112（`13688098810、13881846375` 物流广告）、123（论坛 `可以wx找我15823918878`）、179（`17667566313` 仪器广告）、380（`0769-82716191 / 18820733256 洪先生 / QQ 51007554 / 邮箱18820733256@163。com`）。
- **伪影总体下降**：内部 U+FFFD 从 raw mnbvc_clean2 的 3.2% → **0.5%（2 篇）**；整篇 ≤100 token 0 篇（raw 2.75%）；无控制字符；`bench` 0。
- **但**：mnbvc 原本就是网页文本池（博客/论坛/新闻/软文/SEO），法院/PII 只是最危险的一层；**第二轮揭示更广的“网页内容脏”**（下面 4.2）。

### 4.2 残余问题（clean mnbvc，doc 级，n=400）

> 说明：`d_*` = 整篇文档命中；`f_*` = 随机片段命中。自动标志后附人工判读。

#### A. 内容安全 / 垃圾（P0–P1）

| 类别 | 判据与命中 | 证据 / 备注 |
|---|---:|---|
| **未成年人性内容风险（P0，安全）** | `minor_sexual` 4 篇（1.0%）；人工确认 **1 篇实锤风险（0.25%）** idx 169（3470 token） | idx 169 是讨论“对幼女的偏好…BDSM 的内容…幼女更容易调教使服从”的长文（并混有刑法条文）。其他 3 篇是小说/口语里的“萝莉”（123/144/294）；idx 144 还是“美女董事长被妓女调教”的擦边网文（1145 token）。**建议按安全词表整篇丢；并复核 idx 169 是否需要追查来源。** |
| **赌博/私服/游戏站群** | `d_spin2>0` **2（0.5%）**：idx 94（775 token，赌博链接农场）、149（6619 token，神途/传奇私服刷屏）；`kw_gamble` 3（149/224/378）；`kw_cult` 2（66/396） | idx 94：`新2代理网址（w。23388。com）…欧博亚洲官方注册（w。aLLbetgame。us）…免费足球推介（w。zq68。vip）…新2手机管理端（w。122381。com）`（清洗只拦了 `赌场/博彩/百家乐/…` 词表，**“欧博/新2/足球推介/代理网址”等变体漏了**）。idx 149：`辉煌神途手游1。76…2pk神途发布网…神途变速齿轮…`。idx 224 被同一批“运彩/即时比分云讲堂”等词污染。① 396 是疑似法轮功修炼回忆（敏感话题，非垃圾）。 |
| **品牌词注入/暗链** | 人工确认 3 篇（0.75%） | idx 134（教授简介被插入 `亚搏手机版APP下载副院长` —— “亚搏”是赌博品牌变体）；idx 377（`甘肃秋葵视频app下载施工项目部`、`秋葵视频app下载精神` —— 色情 App 名注入公文）；idx 180（`鸭脖手机版登录是一家专业制造不锈钢天伦的不锈钢加工厂` —— 赌博站名替换“天伦/天轮”）。已过滤 `亚博/威尼斯人` 等，**但拼音变体/“XX手机版APP下载”样式未覆盖**。 |
| **AI 内容农场模板文** | `d_kw_ai_template≥2` 3 篇（0.75%）→ 人工确认 **1 篇（0.25% 文档）= idx 382，24,070 token＝抽样文档总 token 的 4.41%**；模板句 **846 次** | idx 382（shard -019，offset 7,369,042，doc_start 7,357,007，doc_len 24,070）：`达尔文在不经意间这样说过…带着这句话，我们还要更加慎重的审视这个问题…所谓我和鬼怪结婚了，关键是我和鬼怪结婚了需要如何写…这种事实对本人来说意义重大…`。**这是全 profile 单篇最大 token 贡献者（4.4%）的纯垃圾**——第一轮清洗没有针对模板句；建议整篇丢并把 `audit_lib.KW['ai_template']` 入规则。 |
| **伪原创/同义词替换改写** | 自动 `SPUN_HI` 30（7.5%）；人工确认 **22（5.5%）** | 确认名单：5、47、122、131、143、150、180、204、224、236、249、250、266、273、280、286、327、331、338、360、383、397（括号内为典型病句）：5 `差池其准确性…禁绝确…不卖力亦不负任何执法责任`；122 `日常勾当让大师饱赔荣毁值…外采办…十分等候`；131 `根据了精力补测…比赛觉得…做出了奉献`；204 `陈诉称…凌驾7400元…大堂司理/领班…因今后续…划分为`；224 `汗青文明…介入运动…感触感染…情势`；250 `缘故原由…欠好…示意…然则`；266 `邪在…表旬…门生…科场…寰宇团结…年夜学`；273 `史书…职业生计…索取给…不憎恨手…插足`；331 `影戏…受众都是年少人…可行具备…克复平常`；397 `加拿大地域…核查工作中…做为一款…没车祸事故`。自动词表 30 条里 20 是“勾当/泯灭/史书/茄克/移动电话/傻逼/具体指导/水涨船高”等正常词误报。 |
| **广告/营销/导流（硬信号）** | `AD_HARD` **28（7.0%）**；`seo_farm≥2` **19（4.8%）**（≥1：47=11.8%）；`nav_chrome≥2` 6（1.5%）；`ad_or_seo_or_nav` 75（18.8%）；`genre_top=advertorial` 36（9.0%）；宽 `ad_soft≥3` 117（29.3%，不可直接当广告判据） | 硬广告例：idx 9（好莱客企业宣传+展会电话）、25（上海物流公司 `我司…`）、65/371（`厂家直销` 高岭土/扬尘仪）、93（`济阳废铜废铁…上门回收` + 我司）、115（工业显示器产品稿）、157（高空作业）、179（`17667566313…青岛路博建业` 仪器广告）、198（废气净化）、202（回收）、214（月嫂公司）、219（AGV 产品）、240（`视频转换加app下载…免费下载安卓…`）、313（`我们公司保证正品，假一罚十，欢迎咨询我们销售人员`）、327（磁选机厂 `欢迎新老客户带矿样来我公司`）、330（直播课 `扫描二维码回复“直播”`）、367（雨篷厂）、380（不锈钢厂电话/QQ/邮箱）。SEO 例：21/41/54/59/65/68/85/97/149/153/180/213/240/249/338/371（`小编`×N、`排行榜/多少钱/最新版/免费下载/热门标签/厂家直销`）。**注意“我司/本公司/二维码”等词在正经企业新闻/技术文也出现，AD_HARD 里约 1/4 是弱命中**（如 26 InfoQ 活动扫码、67 下载 App Store、90 扫码订阅杂志、107 双十一消费提示、134 已被品牌词污染的教授稿），建议按“≥2 个硬词或单篇电话/微信/QQ 同现”收紧。 |
| **来源/免责/版权等模板尾注** | `NAV_CHROME` ≥1 20（5.0%）、≥2 6（1.5%）；`wechat` 相关见下 | 如 254/282 `本文来源：…`、327 `原标题：…`、247/254 的“版权归原作者所有…转载…”。多为正常转载署名（危害低），建议**按行删除**而不是整篇丢。 |

#### B. 系统性格式伪影（P1，可无损修复 → 强烈建议先做）

| 伪影 | 命中（文档/400） | 例子 |
|---|---:|---|
| **小数点被全角“。”替换** `\d。\d` | **124（31.0%）** | idx 3 `准确率达 99。1%`、`4 秒`；idx 39 `38。24亿元…28。44亿元…3。14%`；idx 82 `2。4877万辆…32。4%`；idx 90 `78。3%`；idx 141 `CC BY-ND 4。0…2。1T`；idx 324 `6。8L…39。06%`；idx 326 `2469。5元`；idx 12 `253。19`（页码被替换）；idx 380 `规格：0。5-200mm`。共 ~数百处。 |
| **全角 URL / 域名** | **95（23.8%）** | idx 3 `原文：http：//mp。weixin。qq。com/s？__biz=…`；idx 24 `https：//www。gcores。com/articles/99804`；idx 147 `http：//sports。sohu。com/…。shtml sports。sohu。com true 搜狐体育 http：//… report 42 …`；idx 380 `【http：//w。dwxingyun。com】` |
| **微信文章跟踪参数/原文尾** | **51（12.8%）** | idx 3/22/26/34/45/46/50/52/67/72…：`原文：http：//mp。weixin。qq。com/s？__biz=…&mid=…&idx=…&sn=…&chksm=…&scene=…&wechat_redirect`（`__biz/&mid/&sn/&chksm/&scene/wechat_redirect` 等） |
| 片段内部 U+FFFD | **2（0.5%）**（fragment 1 篇） | idx 38 `…与另外一位名将金世��相同`；idx 337 `…它并不经常使用�，F代人喜欢…` |
| PUA 私用区字符 | **4（1.0%）**（共 37 字） | idx 28 `…？？谞铃椈珊侠沓惺轨毫\ue78b偯娣e`；idx 340 `？！崩\ue12e下\ue3be姓J`；idx 362 `？；\ue1ff瘹垭…`；idx 380 `不\uf814钢`（37 处，正常应为“锈/锈钢”？） |
| `？` 类乱码/异常标点 | 收紧后 **15（3.75%）** | idx 28（同前）；71 `成交量为？。价格下降了吗？`；120 `…勾引少男？？？`；233 `温暖（且安全？。┯\|摸`；340 `气温？！崩…`；362 `发掘？；…`；380 `…出现？`；43 `…逆变信号。？先由触发器…`；38/337/382/384 等。另有大量 `？` 来自正常问句，未计。 |
| HTML/CSS 残留 | **2（0.5%）** | idx 247 `…nbsp；br /3。不要…nbsp；br /4。…quot；…`；idx 268（另一篇残留） |
| 抓取元数据残留 | 少量 | idx 147 `…shtml sports。sohu。com true 搜狐体育 … report 42 …`；idx 90 开头 `wechat_redirect扫码订阅《中国信息安全》杂志` |
| 电话（业务） | **5（1.25%）** | 同 §4.1 最后一行的 5 篇（9/112/123/179/380），全在广告/论坛里，与广告一起丢或替换 `[电话]`。 |

#### C. 结构 / 长度 / 语言 / 重复

| 类别 | 命中 | 备注 |
|---|---:|---|
| 极短文档 | ≤100 token **0**；≤200 token **15（3.75%）**（137–200 token；如 idx 11 江宏杰八卦 193、24 宝可梦 194、61 ThumbWin 193、232 火星探测器 154、309 “共创美好明天” 137） | 都不是空/坏文档，但信息量偏低；可按阈值 150/200 处理。 |
| 长文档 | >4096 **18（4.5%）**；>8192 3（0.75%）；max 24070（idx 382 AI 垃圾） | 长文档里还有 idx 149（6619，游戏 spam）、396（5143，敏感修炼文）、380（5659，不锈钢广告）；>4096 不直接丢，但与质量规则叠加。 |
| 文档头以标点开头 | 2（0.5%）：51 `。。。。。。。。。。。。。里屋附件只能传2M…`；144 `，我说……` | 标注为低质片段。 |
| 低中文/中英混杂 | `cjk_ratio<0.3` 4（1.0%）：28（乱码）、37（电子烟）、61（ThumbWin）、388（招生） | 极小。 |
| 重复 | `rep20>0.3` 1（0.25%，idx 301，推测为长段重复）；`rep_sent>0.2` 6（1.5%）；line/para 重复 0 | 未发现大范围模板复读（除 idx 382）。 |
| 内容分布（auto genre_top on full doc） | fiction 142、tech 41、gov 36、advertorial 36、edu 33、finance 28、academic 23、other 23、medical 18、exam 5、news 4、forum 6、travel 4、patent 1 | 网文/故事/历史/技术博客居多，属正常中文网页混合池；**advertorial 36（9%）** 是最值得降权的一块。 |
| 敏感话题（不自动过滤） | cult 2（66/396）、drug 1（390）、adult 1（316，艺术评论的“色情”一词误报） | 需 policy 而非正则；396 可能涉及法轮功，建议人工过目。 |
| bench 逐字题面命中 | **0/400**（`bench_q_hit`）；两桶合计 0/800 | 同第一轮口径，只对照本地 docs/bench。 |

**证据摘录（mnbvc；位置 = shard 内 token，doc_len 含 EOS；完整上下文见 `evidence_clean.txt`）：**

| # | 问题 | idx | shard | offset | doc_start / doc_len | 原文摘录 |
|---:|---|---:|---|---:|---|---|
| 30 | **AI 模板文（24070 token，4.4% token）** | 382 | `…-019.bin` | 7369042 | 7357007 / 24070 | `达尔文在不经意间这样说过…带着这句话，我们还要更加慎重的审视这个问题…所谓我和鬼怪结婚了，关键是我和鬼怪结婚了需要如何写…这种事实对本人来说意义重大…`（846 处模板句） |
| 31 | **未成年人性内容风险（P0）** | 169 | `…-007.bin` | 18234834 | 18233495 / 3470 | `…对幼女的偏好…这里涉及到BDSM的内容了，成年男人为什么选择幼女，或许是因为幼女更容易调教使服从…`（只摘必要证据） |
| 32 | 赌博链接农场 | 94 | `…-008.bin` | 59708785 | 59708203 / 775 | `新2代理网址（w。23388。com）…欧博亚洲官方注册（w。aLLbetgame。us）…免费足球推介（w。zq68。vip）…新2手机管理端（w。x2w18。com）` |
| 33 | 神途私服刷屏 | 149 | `…-011.bin` | 40521520 | 40515814 / 6619 | `辉煌神途手游1。76…2pk神途发布网…神途变速齿轮…复仇迷失版本神途网站…` |
| 34 | 品牌词注入（赌博 App） | 134 | `…-011.bin` | 56965901 | 56965768 / 339 | `吕大刚，博士，哈尔滨工业大学…教授，博士生导师，亚搏手机版APP下载副院长。` |
| 35 | 品牌词注入（色情 App） | 377 | `…-019.bin` | 12065745 | 12065633 / 439 | `…甘肃秋葵视频app下载施工项目部…充分发扬了“…诚实守信、追求卓越”的秋葵视频app下载精神。` |
| 36 | 品牌词注入/同义改写 | 180 | `…-017.bin` | 25881464 | 25881281 / 496 | `鸭脖手机版登录是一家专业制造不锈钢天伦的不锈钢加工厂…304不锈钢是制作不锈钢天伦的首选材料…` |
| 37 | 伪原创（免责声明被改写） | 5 | `…-006.bin` | 84395136 | 84394854 / 449 | `…差池其准确性、合理性或完整性提供任何保证且差池因信息的禁绝确…我们概不卖力亦不负任何执法责任…` |
| 38 | 伪原创（游戏稿） | 122 | `…-019.bin` | 31186652 | 31186386 / 1083 | `…日常勾当让大师饱赔荣毁值、然后到荣毁值商城外采办未经高不成攀的梦宠神兽极品配备…十分等候！` |
| 39 | 伪原创（体育稿） | 131 | `…-017.bin` | 40433476 | 40433143 / 433 | `…他经过不懈奋斗根据了精力补测，在赛季尾端逐渐寻回了比赛觉得，为辽篮斩获CBA冠军做出了奉献…情况满格…` |
| 40 | 伪原创（招聘稿） | 204 | `…-004.bin` | 29946561 | 29946229 / 925 | `…到达178。73%，送餐员3月收入凌驾7400元…陈诉称…大堂司理/领班岗位…因今后续…划分为6221元…` |
| 41 | 伪原创（高考稿） | 266 | `…-004.bin` | 46236149 | 46235987 / 693 | `…邪在印度哈吉普尔一场考核表，科场表墙上…门生…寰宇团结…每一一年11月的表旬举动…` |
| 42 | 伪原创（电影稿） | 331 | `…-004.bin` | 54589028 | 54588863 / 1086 | `…男友今日来当这一部比赛敌手影戏的观众…受众都是年少人…克复平常了…` |
| 43 | 硬广告（扫码/直播） | 330 | `…-015.bin` | 21497006 | 21496865 / 1261 | `…千万不要错过这次直播课程。扫描二维码回复“直播”即可加入直播交流群…` |
| 44 | 硬广告（电话） | 179 | `…-019.bin` | 44922634 | 44922409 / 1621 | `…拿起手机来拨打我们的电话。国强等待着您的每一次致电：17667566313 让青岛路博建业科技有限公司为您服务…` |
| 45 | 硬广告（回收/我司） | 93 | `…-021.bin` | 52051165 | 52050875 / 755 | `…济阳弘发物资回收有限公司…请速与我司联系，我司会以合理的价格…上门收购服务…` |
| 46 | 硬广告（假一罚十） | 313 | `…-013.bin` | 23069165 | 23068590 / 606 | `我们公司保证正品，假一罚十，欢迎咨询我们销售人员…` |
| 47 | SEO 农场（范文） | 65 | `…-019.bin` | 77584607 | 77584041 / 4086 | `…什么是高岭土…郑州市华昌机械制造有限公司新闻资讯行业知识正文…小编…`（4086 token） |
| 48 | 电话/QQ/邮箱（广告） | 380 | `…-004.bin` | 54116019 | 54111760 / 5659 | `…【电话：0769-82716192】【移动电话18820733256 洪先生】【QQ：51007554】【http：//w。dwxingyun。com】【邮箱：18820733256@163。com】本公司销售批发各类不锈钢棒…`；同篇 37 处 `不\uf814钢` 私用区字 |
| 49 | 微信原文 URL（全角） | 3 | `…-015.bin` | 5324094 | 5322833 / 1887 | `只需4秒，这个算法就能鉴别你的LV是真是假\n原文：http：//mp。weixin。qq。com/s？__biz=Mzg4NDQwNTI0OQ==&mid=2247523110&idx=3&sn=44632d…&chksm=cfba7e48…&scene=…&chksm=…wechat_redirect` |
| 50 | 全角 URL + 抓取元数据 | 147 | `…-011.bin` | 34727714 | 34727228 / 677 | `http：//sports。sohu。com/20140712/n402151479。shtml sports。sohu。com true 搜狐体育 http：//…。shtml report 42 一个身着蓝白间条衫的勇士…` |
| 51 | 小数点“。” | 39 | `…-021.bin` | 50796234 | 50795873 / 682 | `…投资收益、补贴收入、营业外收支净额分别为38。24亿元、28。44亿元和-20。81亿元。…非经常性损益占利润总额的比重为3。14%…` |
| 52 | 小数点“。” | 324 | `…-008.bin` | 17520368 | 17519785 / 808 | `…百公里油耗仅为6。8L…这份39。06％热效率的答卷…` |
| 53 | FFFD | 38 | `…-006.bin` | 28908182 | 28907333 / 1940 | `…与另外一位名将金世��相同。` |
| 54 | PUA 私用区字 | 380 | `…-004.bin` | 54116019 | 54111760 / 5659 | `钝化液、无毒无害钝化液、不\uf814钢环保钝化液、专利产品不\uf814钢钝化液…`（`不\uf814钢`＝“不锈钢”被字体编码坏掉） |
| 55 | 乱码 + 问号 | 28 | `…-004.bin` | 46297380 | 46297151 / 232 | `…并将拉申设定为负？？谞铃椈珊侠沓惺轨毫\ue78b偯娣e`（3 token 片段即命中） |
| 56 | HTML 实体残留 | 247 | `…-021.bin` | 34849042 | 34848706 / 1160 | `…nbsp；br /3。不要经常以加班或者应酬取消约会…nbsp；br /4。…quot；你爱我，就该听我的话。quot；` |
| 57 | 误报示例：法院词 | 4 / 42 / 111 / 295 | — | — | — | idx 4 `进行初步讨论`、42 `进行初…`、111 `进行初` 命中 `行初`；295 招聘公告 `…被确认为失信被执行人…` 命中 `被执行人`（**不是判决书**） |
| 58 | 误报示例：PII 宽正则 | 185 / 295 / 141 / 227 / 251 | — | — | — | idx 185 仅出现“身份证号码和考试科目”字样（无号码）；141/227/251 是微信参数长 hex 被 `16–19 位数字` 误命中 |
| 59 | 短文档 | 11 / 24 / 61 / 232 / 309 | — | — | — | idx 24 `画出你最爱的宝可梦…原文：https：//www。gcores。com/articles/99804`（194 token）；idx 309 `…真诚期待与您携手，共创美好明天`（137 token） |
| 60 | 代际/标题党网文 | 144 | `…-011.bin` | 57443568 | 57442568 / 1057 | 文档头：`，我说……那个……洛青竹挠了挠自己的头发…超刺激的吻胸吻嘴的小说…`（以标点开头） |

### 4.3 mnbvc 是否值得保留

- **有条件保留；必须先做第二轮清洗。** 好的方面：法院/PII 两大 P0 已清零；EB 结构、EOS、tokenizer 都健康；池 940.37M token、权重 200M 仅 0.21 遍，冗余足。差的方面：**网页层脏得很真实**——22 篇伪原创（5.5%）+ 28 篇硬广告（7.0%）+ 19 篇 SEO 农场（4.8%，部分重叠）+ 1 篇 24k-token AI 模板 + 2 篇赌博/私服 + 3 篇品牌注入 + 15 篇乱码/异常标点 + 5 篇电话；再加 **31% 文档有全角小数点、24% 全角 URL、13% 微信跟踪串**。
- 量化：**内容脏并集（自动偏宽）= 89/400（22.2%）**（`ad_hard`∪`seo≥2`∪`spun_hi`∪`qmark_strict`∪FFFD∪PUA∪HTML∪spin2∪minor_sexual∪AI∪…，已排除全角标点/微信参数）；人工收紧后估计 **~18–20%** 文档至少命中一类需处理的内容问题。格式伪影（全角标点/URL/微信串）可无损修，修完不丢内容。粗估第二轮丢 12–18% 文档后剩 ~780–830M token，200M 权重 = 0.24–0.26 遍，**仍可保留 25% 权重**。
- 如果不做第二轮清洗：不建议原样用于 25% 权重的知识 CPT（会教 `28。44亿元` 式小数、模板句、伪原创病句、`亚搏手机版APP下载` 式注入）；至少把 mnbvc 权重降到 10–15% 并接受上述噪声。

---

## 5. 第二轮清洗/掩码规则（可执行；未在 002 上执行）

### 5.0 通用约定

1. 仍在 **解码文本（按 EOS 切整篇文档）** 上做规则→`tokenizer65k.encode(add_special_tokens=False)`→回写 EOS=1；不要对 uint16 id 直接替换。重编码 token 数会变（删行/归一后），要重算 `train_tokens` 与 shard 大小；**manifest 的 sample_weight 不变（800M）**。
2. 输出到新目录（如 `cpt800m_clean_v2/`），保留原 `cpt800m_clean` 不动；每篇打 `rule_id`、`doc_id`、`shard`、`token_start/token_end`，写 before/after 统计；清洗后**再抽 400/桶** 复验（同 §6 指标应≈0）。
3. CPT 中“掩码”优先形态：**整篇丢**（去 EOS span）> 删行/删段重编码 > 字段替换占位符（`[电话]`/`<REDACTED>`/`[URL]`）> 降权；不要留空 EOS 占位。若训练器支持 per-token loss mask，可对敏感 span 设 loss=0，否则删行/丢篇。
4. 评测去泄漏：本轮两桶 `bench_q_hit = 0/800`；仍建议清洗后做 n-gram 对照本地 `docs/bench` + 公开题库（规则过滤替代不了专门去泄漏）。

### 5.1 code（P1 规则即可，不必大动）

```python
import re, ast, textwrap

TEST = re.compile(r"(?m)^\s*(?:async\s+)?def\s+test_\w+|\bclass\s+Test\w*\b|"
                  r"\b(?:import|from)\s+(?:pytest|unittest|mock)\b|unittest\.TestCase|"
                  r"\bself\.assert(?:Equal|NotEqual|True|False|In|IsNone|Raises|AlmostEqual|Regex)\s*\(|"
                  r"@(?:Test|ParameterizedTest)\b|\basssert_eq!|\bassert!\s*\(|^\s*func\s+Test\w+\s*\(\s*t\s+\*testing\.T")
AUTO = re.compile(r"Generated by (?:Django|the protocol buffer)|DO NOT EDIT|MACHINE GENERATED|"
                  r"Autogenerated by Cheetah|generated by Swagger|OpenAPI document|generated by inriaxmlwrapper|"
                  r"Generated automatically|autogenerated file|@generated")
LIC = re.compile(r"GNU (?:Lesser |Affero )?General Public License|GNU GENERAL PUBLIC LICENSE|"
                 r"MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE|"
                 r"This program is free software|You should have received a copy|"
                 r"Licensed under the Apache License|The MIT License|Permission is hereby granted|"
                 r"All rights reserved|SPDX-License-Identifier|Copyright \(c\)\s*\d{4}")
SECRET = re.compile(r"(?i)(?:SECRET_KEY|api[_-]?key|apikey|access[_-]?token|auth[_-]?token|secretKey|accessKey|"
                    r"password|passwd|pwd)\s*[:=]\s*['\"][^'\"\n]{4,}['\"]|"
                    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}|LTAI[0-9A-Za-z]{12,}|"
                    r"ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|[a-z]+://[^\s'\":/@]+:[^\s'\":/@]{3,}@")

def code_round2(doc_text):
    rules = []
    # C1 丢 test 文件（整篇）：全文 test 判据 >=2，或 unittest/pytest + 至少 1 个 def test_
    if len(TEST.findall(doc_text)) >= 2 or ("unittest.TestCase" in doc_text and "def test_" in doc_text):
        return None, ["C1_test"]
    # C2 丢自动生成文件
    if AUTO.search(doc_text):
        return None, ["C2_autogen"]
    # C3 丢非 py2 的语法坏文件（先留 py2 合法的）
    try:
        ast.parse(doc_text)
    except SyntaxError:
        py2ish = re.search(r"(?m)^\s*print\s+[^(\n]|except\s+[A-Za-z_.]+\s*,\s*\w+\s*:|"
                           r"\bxrange\(|\bunicode\(|\braw_input\(|^\s*exec\s+\w|^\s*0[0-7]+\b", doc_text)
        if not py2ish:
            return None, ["C3_syntax"]
    # C4 license 残留（只有 4 篇左右）：删 license 块行；删完 <200 token 或文本像 license 则丢
    if LIC.search(doc_text):
        lines = doc_text.split("\n"); keep = []
        for l in lines:
            if LIC.search(l):
                continue
            keep.append(l)
        doc_text = "\n".join(keep)
        rules.append("C4_license_lines")
        if len(doc_text.split()) < 50:
            return None, rules + ["C4_license_only_drop"]
    # C5 secret：整行删除或值替换 <REDACTED>
    if SECRET.search(doc_text):
        doc_text = "\n".join("<REDACTED>" if SECRET.search(l) else l for l in doc_text.split("\n"))
        rules.append("C5_secret_mask")
    # C6（可选，若 code 桶要纯英文）删含 CJK/日/韩/俄的行；整篇比例 >=2% 则丢或保留注释
    # if re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u0400-\u04ff]", doc_text): ...
    return doc_text, rules
```

- **C1（丢 test，~29 篇 / 7.25%）**：判据 `TEST findall ≥2` 或（`unittest.TestCase` 且 `def test_`）。误杀风险：工具函数 `def test_connection`、`def describe`、`setup(self)`、`pytest.main` 安装器（本批 9 条误报）——用“≥2 个 test 特征或 unittest+def test_”可把误报压到 <1%；抽 50 篇人工确认。**不要用 `rep_line` 或单次 `test` 字样**。
- **C2（丢 autogen，11 篇 / 2.75%；自动 14 篇）**：`AUTO` 命中整篇丢（protobuf/TF ops/Django migration/OpenAPI/Swagger/Cheetah/sphinx-quickstart）；注意排除“脚本里生成字符串/仅 import _pb2/说明文档”3 类误报（163/239/376）。`# noqa`/`pylint`/`type: ignore` 不算，不建议仅因 lint 注释丢。
- **C3（丢语法坏，~9 篇 / 2.25%）**：`ast.parse` 失败且无 py2 特征 → 丢。py2 的 16% 文档保留（模型兼容旧代码；若只想要可执行 py3 再单独筛）。`idx 89/126/164/174/186/201/257/382/107` 为例。
- **C4（license，~1%）**：仅 3–4 篇 docstring 内 GPL 正文 + idx 315 GPL 链接；删命中行/块，或直接丢这 4 篇更省事（<1%）。
- **C5（secret，5 篇 / 1.25%，其中 2 篇像真的）**：`SECRET` 命中的整行替换 `<REDACTED>` 或删行；**idx 195（Django SECRET_KEY）与 idx 376（阿里云 accessKey）建议人工核验并丢弃该行/该篇**。占位词（`s3cr3t`、`user:password@localhost`）同样 mask，成本忽略。
- **C6（自然语言，可选）**：`cjk_any>0` 12 篇（3.0%）——主要是注释/docstring/本地化字典/测试字符串；若 code 桶定位英文可删含 CJK 的行，整篇 CJK 行 ≥3 行（2.0%）可丢；保留也无害（可读中文注释）。
- **C7（降权，不丢）**：`comment_char_ratio>0.3` 21 篇（5.2%）、`comment_run≥20` 6 篇（1.5%）、`d_prose_lines≥5` 17 篇（4.2%）→ 知识密度低，可把权重乘 0.5 或保持。
- **C8**：`rep20>0.3` 的 9 篇是结构化重复代码，不建议按重复丢；如需全局去重再做文档 sha1（fixed2 已做文件级去重）。

### 5.2 mnbvc（第二轮 P0/P1 规则，收益大）

```python
import re

# ---------- P0：安全/垃圾 整篇丢 ----------
CSAM_RISK = re.compile(r"(?:幼女|幼童|萝莉|恋童|破瓜).{0,40}(?:调教|偏好|性欲|BDSM|性行为|插入|裸)|"
                       r"(?:调教|偏好|性欲|BDSM).{0,40}(?:幼女|幼童|恋童|破瓜)")
GAMBLE_SPAM = re.compile(r"欧博|亚搏|亚博|威尼斯人|新濠|太阳城|永利|凯时|乐鱼|爱游戏|九游会|AG真人|百家乐|娱乐城|"
                         r"真人视讯|炸金花|线上娱乐|信誉平台|现金网|时时彩|六合彩|北京赛车|PK10|老虎机|电子游艺|"
                         r"体育投注|足球推介|买球|赌球|赌博|博彩|彩金|首存|返水|注册送|棋牌|彩票|捕鱼|"
                         r"神途|传奇私服|新开传世|发布网|高爆率|打金|元宝回收|新2代理|新2手机", re.I)
BRAND_INJECT = re.compile(r"[A-Za-z\u4e00-\u9fff]{2,8}(?:手机版|手机APP|APP下载|app下载)(?:登录|注册)?|"
                          r"鸭脖手机版|亚搏手机版|秋葵视频app|亚博手机|威尼斯人官网|(?:w|www)\。[a-z0-9]{2,}\.(?:com|vip|us|net)")
AI_TEMPLATE = re.compile(r"在不经意间这样说过|说过这样一句名言|说过一句富有哲理的话|曾经提到过|"
                         r"带着这句话|带着这些问题|我们还要更加慎重的审视这个问题|"
                         r"这句话把我们带到了一个新的维度|这启发了我接下来如何发展|"
                         r"所谓.{0,30}，关键是.{0,30}需要如何写|到底应该如何实现|"
                         r"仍然代表了一定的意义|这不禁令我深思|这种事实对本人来说意义重大")
SPUN = re.compile(r"然则|欠好|缘故原由|攻讦|泯灭|差池|禁绝|泉源网络|勾当|饱赔|荣毁值|承继|十分等候|"
                  r"做出了奉献|情况满格|内亲了一口|凌驾|汗青|介入运动|感触感染|相识到|门生|科场|"
                  r"寰宇团结|轨造|表旬|考核逆脚|一泰半|相有那么一点|陈诉指出|司理|差别岗位|因今后续|"
                  r"运彩|即时比分|鸭脖手机版|史书|职业生计|索取给|不憎恨手|插足|随同湖人|起著|"
                  r"练级消亡|妩媚的|受众都是年少人|影戏|可行具备|如许|克复平常|若尼克|有益时间|"
                  r"技术气力|投影工作能力|具体指导|做为一款|没车祸事故|核查工作中|加拿大地域|诊疗枪|"
                  r"付出宝|一泰半|准时积聚|难遏制|费钱理想|趋之若鹜的新宠儿|除役|我国教练组")
AD_HARD = re.compile(r"厂家直销|订购热线|咨询热线|客服热线|欢迎来电|欢迎咨询|诚招代理|加微信|加我微信|"
                     r"微信号[:：]|QQ号[:：]|扫一扫|扫码关注|点击领取|点击下载|下载APP|APP下载|旗舰店|"
                     r"正品保证|假一赔十|假一罚十|包邮|特价|光临洽谈|价格优惠|免费领取|限时优惠|立即咨询|"
                     r"在线咨询|热线电话|一件代发|批发价|免费试听|买一送一|秒杀价|立即下载|免费体验|"
                     r"0元领|领取优惠|来电垂询|光临惠顾|欢迎选购|欢迎致电|我司|本公司|我公司|咨询我们|"
                     r"欢迎联系我们|免费获取|免费下载|立即领取|点击进入|点击查看|关注公众号|长按识别|"
                     r"扫码|二维码")
SEO_HI = re.compile(r"小编为大家|小编推荐|相关文章|相关推荐|为你推荐|推荐阅读|排行榜|十大品牌|哪家好|"
                    r"哪个好|价格表|收费标准|厂家供应|厂家批发|上门服务|正规机构|专业鉴定|快速办理|"
                    r"方法有哪些|怎么治|如何治疗|有哪些品牌|图片大全|在线观看|免费观看|全集在线|"
                    r"下载地址|百度云|资源下载|破解版|最新版|手机版|官方版|正版下载|软件下载|游戏下载|"
                    r"免费咨询|立即咨询|专家一对一|一对一指导|正规医院|专科医院|祖传秘方|偏方|根治|"
                    r"原文链接|原文：|本文来源|来源[:：]|编辑[:：]|责任编辑|点击阅读原文|阅读原文|了解更多|长按二维码")

def mnbvc_round2(text):
    out = []
    # M1 安全 P0 → 丢
    if CSAM_RISK.search(text):
        return None, ["M1_safety"]
    # M2 赌博/私服/品牌注入（>=1 强命中）→ 丢；单独“彩票/捕鱼”可能正常，需人工/上下文
    if GAMBLE_SPAM.search(text) or (BRAND_INJECT.search(text) and not re.search(r"手机(?:版)?(?:下载|应用|App)?(?:商店|市场)", text)):
        return None, ["M2_gamble_brand"]
    # M3 AI 模板（>=2 句）→ 丢
    if len(AI_TEMPLATE.findall(text)) >= 2:
        return None, ["M3_ai_template"]
    # M4 伪原创（SPUN 命中 >=2 个不同词，或命中 >=3 次）→ 丢
    m = SPUN.findall(text)
    if len(set(m)) >= 2 or len(m) >= 3:
        return None, ["M4_spun"]
    # M5 硬广告/SEO 农场：>=1 强广告词 + >=2 其他，或 SEO>=3，或 电话/微信/QQ 同现 → 丢
    if len(set(AD_HARD.findall(text))) >= 2 or len(SEO_HI.findall(text)) >= 3 or \
       (re.search(r"(?<!\d)1[3-9]\d{9}(?!\d)", text) and (AD_HARD.search(text) or re.search(r"微信|QQ|电话|热线", text))):
        return None, ["M5_ad_seo"]
    # M6 乱码/异常符号 → 丢（或先修）
    if re.search(r"[\ue000-\uf8ff\ufffd]", text) or re.search(r"？？|？。|。？|？[\u4e00-\u9fff]{0,2}[a-z]", text):
        return None, ["M6_garble"]
    # ---- 行级清洗（不丢篇） ----
    lines = []
    for l in text.split("\n"):
        if re.search(r"(?:原文|链接|来源|ref)\s*[:：]?\s*(?:https?：//|www。)|"
                     r"https?：//mp。weixin。qq。com|__biz=|&mid=\d+&idx=|chksm=[0-9a-f]{8,}", l):
            continue  # 删原文/微信 URL 行
        l = l.replace("nbsp；", " ").replace("quot；", '"').replace("nbsp;", " ")
        l = re.sub(r"\bbr\s*/?\s*(?=\d|$)", "\n", l)
        lines.append(l)
    text = "\n".join(lines).strip()
    # 全角→半角（仅数字/URL 上下文，避免动中文句号）
    text = re.sub(r"(?<=\d)。(?=\d)", ".", text)
    text = text.replace("：//", "://")
    text = re.sub(r"(?<=[A-Za-z0-9])。(?=(?:com|cn|org|net|html|htm|php|aspx|gov|edu|info|io)\b)", ".", text)
    text = text.replace("％", "%")
    return text, ["M7_normalize"]
```
- **M1（安全，P0）**：固定只命中 1 篇 [169]；建议同时人工过目 idx 144（擦边网文标题）。误杀风险：正常刑法/科普文章谈“幼女”可能被 `CSAM_RISK` 误伤（需 `调教/偏好/BDSM/性行为` 同现才触发；若想更保守，只丢“幼女+调教/偏好/BDSM”同篇）。
- **M2（赌博/品牌注入，0.5–1.25%）**：本批 [94],[149],[180],[134],[377]（+ idx 224 含“运彩”）。注意“亚博/太阳城/永利/开元”在历史/公司名里会误伤（第一轮清洗 stats 已列过）；规则里用“手机版/APP下载/代理网址/w。xxx。com”等**上下文**再判，或对单命中人工抽检。
- **M3（AI 模板，1 篇 = 4.4% token）**：收益/代价最高的一条；另 2 篇 [22]/[333] 只是“曾经提到过”的普通文章，用 `>=2 个不同模板短语` 可排除；`audit_lib.KW['ai_template']` 也可直接用。
- **M4（伪原创，~5.5%）**：建议 `SPUN` 用“不同词 ≥2”或“≥3 次”的阈值（单命中多是正常词误报：勾当/泯灭/史书/茄克/移动电话等可先从词表剔除）；发现的 22 篇名单见 §4.2，可作验证集。
- **M5（广告/SEO）**：`AD_HARD` 28 篇里约 1/4 是弱命中（二维码/我司出现在技术文/企业新闻），用“≥2 个硬词 或 电话/QQ/微信号与硬词同现 或 SEO≥3”较稳（估计 15–20 篇 3.75–5%）；`相关文章/来源/免责声明/版权` 类只删行不丢篇（它们常出现在正常文章尾部）；`advertorial` 36 篇（9%）可整体权重 ×0.5 降权，不要全丢。
- **M6（乱码）**：FFFD 2 + PUA 4 + `？` 异常 15（去重后 ~18 篇，4.5%）；也可只删含乱码的行；PUA 的 `不\uf814钢` 可 `re.sub(r"[\ue000-\uf8ff]", "锈"?)` 不一定可靠——建议丢该行（idx 380 本来就广告）。
- **M7（全角标点/URL/微信，31%/23.8%/12.8%）**：**无损规范化，不丢内容**。先删 `原文：http：//mp。weixin。qq。com/…` 整行，再把剩余 URL 的 `：//`、`。com` 改半角；`数字。数字` → `.`；`％`→`%`。**对“数字。数字”几乎零误杀**（中文里 `.` 仅在数学/数字出现）；URL 只改域名后缀前的 `。`。执行顺序：先删 URL 行再做数字归一，避免 URL 参数里的数字被意外改。
- **M8（HTML 实体）**：`nbsp；`/`br /`/`quot；` 等只出现在 2 篇（0.5%）；做行内替换即可（若保留）。
- **M9（电话，5 篇 1.25%）**：`AD_HARD` 丢篇时自然覆盖 9/112/179/380，余 123（论坛）可 mask `[电话]`；或全局 `(?<!\d)1[3-9]\d{9}(?!\d)`→`[电话]`（会误伤少量数字串，建议只对广告/论坛）。
- **M10（极短）**：无 ≤100 token；`≤200 token` 15 篇（3.75%）— 若要求信息密度可丢或阈值设 150；不要按“短”误伤 61（ThumbWin 是正常技术文）。
- **M11（长文档）**：18 篇 >4096；其中 382（AI 垃圾）已在 M3 丢；149（神途）在 M2 丢；396（敏感修炼）、380（广告）按规则处理；其余正常长文保留。
- **M12（重复/模板尾）**：`rep20>0.3` 仅 1 篇（301）；`rep_sent>0.2` 6 篇；建议对 `来源：/原标题/免责声明/版权声明/上一篇/下一篇` 行删行即可。

### 5.3 第二轮执行顺序 & 权重影响

1. **先做无损项**：M7（`。`→`.`、URL/微信串归一/删除）+ M8（HTML 实体）→ 不丢文档、影响 31%/24%/13% 文本的“格式税”立即消失，也修复依赖半角 URL/数字的下游特征与评测。
2. **再做整篇丢（P0→P1）**：M1 安全 → M2 赌博/品牌注入 → M3 AI 模板 → M4 伪原创 → M5 广告/SEO → M6 乱码 → M9 电话/mask → M10 短文档（可选）。
   - 粗估文档级：M1 1、M2 5、M3 1、M4 ~22、M5 ~20–28、M6 ~18、M10 15（可选）——**去重后约丢 55–70 篇 = 14–18% 文档**（其中 M7 不丢篇）；剩余 **~780–830M token**，对 200M 权重 = **0.24–0.26 遍**，无需补池/调权（200M 权重/25% 不变）。
3. **code**：C1 test（29 篇 7.25%）+ C2 autogen（11 篇 2.75%）+ C3 坏语法（9 篇 2.25%）+ C4 license（4 篇 1%）+ C5 secret mask（5 篇 1.25%，2 篇像真）→ 丢约 **12–14% 文档**（token 约 15–19%），剩 **~0.55–0.60B token**，120M 权重 = 0.19–0.22 遍，权重不变。
4. 清洗后复验（固定新种子抽 400/桶）：`seam/拼接 → 0`（code）；`d_test → 0`；`d_license → ≤1`（GPL 正文 = 0）；`d_secret → 0`（或仅 `<REDACTED>`）；`d_autogen → 0`；`legal_*` 各项 0；`minor_sexual` 0；`ai_template≥2` 0；`spun_hi` 与人工抽检接近 0；`ad_hard`/`seo≥2` 接近 0；`fullstop_decimal` / `url_fullwidth` / `wechat_params` → 0；`fffd/PUA/异常问号` → 0。

---

## 6. 优先级汇总 & 是否保留该 profile

| 优先级 | profile | 动作 | 命中/收益 | 风险/备注 |
|---|---|---|---|---|
| **P0** | mnbvc | 删未成年人性内容风险（idx 169 类词表 + 人工过目 144） | 1 篇（0.25%）但安全红线 | 词表要“幼女/幼童+调教/BDSM/性行为”同现，避免误伤刑法科普 |
| **P0** | mnbvc | 删 AI 模板文（`ai_template≥2`） | 1 篇 = **24,070 token（4.4% 抽样 token）** | 收益最大的一条；注意 `曾经提到过` 单词误报，用 ≥2 句 |
| **P0** | mnbvc | 删赌博/私服/品牌注入（`GAMBLE_SPAM`/`BRAND_INJECT`） | ~5 篇（1.25%）；94/149/134/377/180 | 亚博/永利等会误伤历史/公司名，需上下文或人工 |
| **P0** | mnbvc | **全角标点/URL/微信串归一（M7）** | 31% / 23.8% / 12.8% 文档 | 无损、零误杀（只做 `数字。数字`、`：//`、`。com`→`.com`） |
| **P1** | mnbvc | 丢伪原创（SPUN≥2 不同词） | 22 篇（5.5%） | 词表含正常词，需“≥2 不同词/≥3 次”；可建验证集 |
| **P1** | mnbvc | 丢硬广告/SEO（AD_HARD≥2 或 SEO≥3 或电话同现）；删来源/免责/原文行；advertorial 降权 | 硬广 28（7.0%）、SEO≥2 19（4.8%）、advertorial 36（9%） | 我司/二维码在正经文也有；只删行不丢篇更稳 |
| **P1** | mnbvc | 丢 FFFD/PUA/异常 `？` 乱码、HTML 实体行、电话 mask | ~18 篇（4.5%）+ 5 篇电话 | 问号规则要限定“？？/？。/。？/？CJK？”，别误伤正常问句 |
| **P1** | code | C1 丢 test（`TEST≥2` 或 unittest+def test_） | ~29 篇（7.25%） | fixed2 前 3 行规则漏掉；本次规则可补 |
| **P1** | code | C2 丢 autogen（AUTO，排除 3 条误报） | 11 篇（2.75%） | 不要因 `# noqa` / 仅 import `_pb2` 误丢 |
| **P1** | code | C3 丢非 py2 语法坏文件 | 9 篇（2.25%） | 先剔除 py2 特征（20/114/196 等属正常 py2） |
| **P1** | code | C5 secret mask/delete（2 篇像真：195/376）+ C4 license 删行/丢 4 篇 | 5 篇（1.25%）、~1% | 别把占位密码误当泄漏，直接统一 mask 即可 |
| **P2** | code | 可选：C6 CJK 行删/丢；C7 长注释降权；C8 不按 rep 丢 | 3.0% / 5.2% | 保留亦无害 |
| **P2** | mnbvc | 极短（≤200 token, 15 篇）丢/阈值；去重（rep_sent 6 篇）；标题党/擦边网文人工复核 | 3.75% / 1.5% | 非主要矛盾 |

**是否还值得保留该 profile？**
- **code：值得保留，且是两桶里最干净的。** 拼接已被整桶替换解决、规范 tokenizer、无 >4096/无空文档/无控制符；只差一轮轻量 P1（test/autogen/坏语法/secret/license）。保留 15% 权重与 120M 不动。
- **mnbvc：清理后值得保留，不清理则不建议原样入训。** 法院/PII 已经清零（最大风险消除），但大量“网页内容层”脏（伪原创 5.5%、广告 7%、SEO 4.8%、AI 模板 1 篇占 4.4% token、乱码 4.5%、全角标点 31%）。第二轮规则可拿掉 ~14–18% 文档，剩 ~780–830M token 依然能支撑 200M 权重（0.24–0.26 遍）→ **清洗后保留 25%**；若本轮不做，建议把 mnbvc 权重降到 ≤10–15%（如 320M wiki / subject 补位），并接受噪声风险。

---

## 7. 局限

1. 每个 profile 400 个随机 token 位置片段（≥150 要求），另有 400 篇整篇；**按 token 位置均匀抽样** → doc 级命中率是“token 加权”的（长文档更易入样：整篇均值 1389/1366，全池均值约 1014/542）；不是均匀抽文档的文档占比。若要“每文档等概率”的估计需按 1/doc_len 逆加权。
2. 片段解码仍截 4096 token（code 0 条；mnbvc 5 条），对长文档（>4096 的 18 篇）的片段级问题会低估；doc 级标志已用整篇（`full_*.jsonl`），所以主要结论不受此限。
3. 自动正则（`SPUN_HI`、`AD_HARD`、`SEO_HI`、`TEST`、`LIC` 等）已逐条人工抽读校准，但仍可能有漏报/误报；本报告对关键类别同时给了“自动/人工确认”两个数字。伪原创/机翻的完整召回需要 PPL/分类器，不可能只靠词表。
4. `bench` 只对照本地 `docs/bench`（3079 条归一化 question pattern）；不覆盖其他公开题库，也不能识别答案改写型泄漏。
5. mnbvc 19/22 shard 命中（未命中 003/014/022 三个极小片共 <0.2% token）；code 4/4 命中。
6. 只审了 code/mnbvc 两个 profile，未重新审计同包的 wiki/subject/edu/k12（由 knowledge 组负责）；`cpt800m_clean` 的 manifest 权重/总量未改动验证（只读）。
7. 本轮**只审计、给规则，没有执行任何清洗/掩码/训练/commit**。

---

## 8. 复现（本地 PowerShell；`.cache/cpt800m_clean_mixed_audit/`）

```powershell
python .cache/cpt800m_clean_mixed_audit/sample_clean.py --workers 8   # 只读 SFTP 采样（400/桶，种子 20261224/20261225）
python .cache/cpt800m_clean_mixed_audit/fetch_heads.py               # 文档头 256 token
python .cache/cpt800m_clean_mixed_audit/fetch_full.py                # 整篇 EOS 文档（400/桶）
python .cache/cpt800m_clean_mixed_audit/decode_all.py                # 片段解码
python .cache/cpt800m_clean_mixed_audit/analyze_clean.py             # 特征 + summary_clean.json
python .cache/cpt800m_clean_mixed_audit/recalibrate.py               # 高精度计数（recalibrated.txt）
python .cache/cpt800m_clean_mixed_audit/recalibrate2.py              # 校准2 + 元数据（recalibrated2.txt）
python .cache/cpt800m_clean_mixed_audit/probe_mnbvc_clean_calib.py   # mnbvc 命中上下文（mnbvc_clean_calib.txt）
python .cache/cpt800m_clean_mixed_audit/probe_code_clean_calib.py    # code 命中上下文（code_clean_calib.txt）
python .cache/cpt800m_clean_mixed_audit/make_evidence_clean.py       # evidence_clean.txt
python .cache/cpt800m_clean_mixed_audit/extra_check.py               # canonical roundtrip + PUA
```

- 文件清单：`sample_clean.py`、`fetch_heads.py`、`fetch_full.py`、`decode_all.py`、`audit_lib.py`（复用第一轮）、`analyze_clean.py`、`recalibrate.py`、`recalibrate2.py`、`probe_*_calib.py`、`make_evidence_clean.py`、`extra_check.py`；数据：`samples_*.jsonl`、`tokens_*.npz`、`decoded_*.jsonl`、`heads_*.jsonl`、`full_*.jsonl`、`features_*.jsonl`、`review_*.txt`、`summary_clean.json`、`recalibrated*.txt`、`code_clean_calib.txt`、`mnbvc_clean_calib.txt`、`evidence_clean.txt`、`cpt800m_clean_manifest_copy.json`、`cpt800m_clean_manifest.sha256.txt`。
- 只读保证：所有远端访问均为 SFTP `open(...,"rb")` 的 `seek/read`；没有写 002 任何路径；未执行训练/评测/修改 manifest。

*本报告只做第二轮审计并给出规则；所有规则均未在 002 上执行。*
