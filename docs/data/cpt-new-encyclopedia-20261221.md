# cpt_new/encyclopedia — 新增中文维基（20261201 dump）+ 高质量中文 edu 审计、清洗与去重 — 2026-12-21

> 机器：002（112 核 / 1 TB 内存，`/root/autodl-tmp` 约 106G 可用；本轮下载+中间产物约 12G，已清理零字节 `.part` 文件，其 `.part.done` 目录留作断点记录）。
> 输出：`002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/encyclopedia/`（`zhwiki/` 2 shards、`zh_edu/` 8 shards、`manifest.json`、`zhwiki/manifest.json`、`zh_edu/manifest.json`、`_verify_final.json`、`_qa_encyclopedia.json`）。
> tokenizer：`/root/autodl-tmp/tokenizer65k/tokenizer.json`（vocab 65,536，uint16 little-endian，**EOS=1**，PAD=0，无 post-processor；每篇末尾恰好一个 EOS，token id 不含 0/1）。
> **未训练、未改 checkpoint、未 git commit；只用新料**（没有用旧 ultrafine / ladder / megamath）。
> 本报告所有 "token" 若未特别说明 = 根目录 manifest 口径：uint16 个数（**含每篇末尾 EOS**）；`content_tokens = tokens − docs`。

## 0. 一句话结论

| 源 | 下载 | 原始 → clean（去重前） | 对既有已用料去重 | 补充清洗 | **最终交付** |
|---|---|---|---|---|---|
| **zhwiki**（2026-12-01 dump） | `zhwiki-20261201-pages-articles.xml.bz2` **3,473,127,205 B**（md5 校验通过；官方直连 ~48KB/s，改官方 listed 的 Umeå 镜像 24 连接并行） | 4,994,721 页 → ns0 3,032,905 页 → 非重定向条目 **1,568,491 篇** → stage1 clean **619,213 篇 / 887,075,662 字符 / 689,058,542 pre-tokens** | 全文 token-hash 命中 **23 篇 / 7,137 tok**；另 128-token 前缀命中 **1,412 篇 / 1,765,260 tok**；再补「首段归一化指纹」命中 **548,150 篇 / 602,611,755 tok（占 pre-token 87.45%）** | 模板挖空残句（法国市镇小条目为主）二次过滤 **16,409 篇 / 2.81M tok** | **53,219 篇 / 79,120,579 tok（含 EOS）/ 79,067,360 content-token / 158,241,158 B / 2 shards**；**未达 0.3–0.6B 目标**，不用重复凑 |
| **zh_edu**（chinese-fineweb-edu-v2 00000+00001） | 2 × parquet **1,945,138,380 B**（sha256 校验通过，hf-mirror） | **600,542 行 / 1,286,593,778 字符** → clean **518,810 篇 / 936,562,482 字符 / 536,070,639 tok**（保留 86.39% docs） | 对既有已用 union：全文 **115,703 篇 / 84,682,117 tok** + 128 前缀 **32,065 篇 / 28,094,218 tok**（合计 **147,768 篇 / 112,776,335 tok = 21.04%**）；新料内自重复 479 篇 + 新目标（CWT）1 篇 | — | **370,562 篇 / 422,808,842 tok（含 EOS）/ 422,438,280 content-token / 845,617,684 B / 8 shards**；**在 0.3–0.6B 目标内** |

**总交付：423,781 篇 / 501,929,421 tok（含 EOS）/ 501,505,640 content-token / 1,003,858,842 B（~0.94 GiB）**。
**EOS/格式校验：10/10 shard 全过**（`EOS 数 == docs`、末 token == 1、无连续 EOS/空文档、无 token 0、min=1 max=65535、字节数==tokens×2、与 stats 完全一致）。

---

## 1. 交付清单

```
002:/root/autodl-tmp/corpus-knowledge-cpt/cpt_new/encyclopedia/
├── manifest.json                   # 总 manifest（profiles.zhwiki / profiles.zh_edu；含 source、dedup、qa、verify、每 shard sha256）
├── _verify_final.json              # 10 shard EOS/格式全量校验
├── _qa_encyclopedia.json           # 320+320 篇保留样本特征汇总 + 各 20 条抽检
├── _qa_zhwiki.json / _qa_zh_edu.json   # 各源 QA 汇总 + 20 条抽检
├── zhwiki/
│   ├── manifest.json               # profile manifest（zhwiki）
│   ├── _zhwiki_stats.json          # stage2 全量统计（去重命中、per-profile、drop、长度分位）
│   ├── zhwiki-20261201-000.bin     # 60,000,404 tok / 35,729 docs / 120,000,808 B
│   └── zhwiki-20261201-001.bin     # 19,120,175 tok / 17,490 docs /  38,240,350 B
└── zh_edu/
    ├── manifest.json
    ├── _zh_edu_stats.json
    ├── zh_edu-000.bin  60,001,733 tok / 52,631 docs / 120,003,466 B
    ├── zh_edu-001.bin  60,001,215 tok / 52,542 docs / 120,002,430 B
    ├── zh_edu-002.bin  60,000,387 tok / 52,661 docs / 120,000,774 B
    ├── zh_edu-003.bin  60,000,665 tok / 52,562 docs / 120,001,330 B
    ├── zh_edu-004.bin  60,000,256 tok / 52,235 docs / 120,000,512 B
    ├── zh_edu-005.bin  60,000,532 tok / 52,951 docs / 120,001,064 B
    ├── zh_edu-006.bin  60,000,498 tok / 52,590 docs / 120,000,996 B
    └── zh_edu-007.bin   2,803,556 tok /  2,390 docs /   5,607,112 B
```

- 各 shard sha256 见 `manifest.json`（`profiles.*.sha256`）与 `_verify_final.json`。
- 构建/审计脚本（002）：`/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/`；本地同源副本：`ops/data/_cpt_new_encyclopedia/`；下载产物：`/root/autodl-tmp/new_src/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2`、`/root/autodl-tmp/new_src/zh_edu_v2/00000.parquet`、`00001.parquet`。
- 复现入口：`dl_par.py`（并行 range 下载）、`wiki_stage1.py`（XML→clean/filter）、`wiki_stage2.py`（tokenize+去重+gap 过滤）、`zh_edu_build.py clean|tokenize`、`build_new_target_index.py`、`verify_final.py`、`qa_audit.py`、`build_manifest.py`，以及 `wiki_clean_v2.py`、`zh_edu_clean.py`、`build_old_lead_index.py`、`shuffle_kept.py`。
- 本地审计缓存：`ops/data/_cpt_new_encyclopedia/remote_result/`（manifest/stats/qa/verify/drop_samples/320 篇 QA 全文）。

---

## 2. 下载：来源、文件、大小、哈希、日期

### 2.1 zhwiki（最新官方 dump，未用 HF 20231101 回退）

| 项 | 值 |
|---|---|
| 文件 | `zhwiki-20261201-pages-articles.xml.bz2`（run 2026-12-01 的 latest，不是 2023-11 的 HF 快照） |
| 大小 | **3,473,127,205 B**（HEAD Content-Length；官方 latest 与镜像一致） |
| Last-Modified | **Wed, 02 Dec 2026 00:07:47 GMT** |
| md5 / sha1 | `2b4d77b3c12f0aff1cfb4e1a57846d34`（与官方 run `dumpstatus.json` 的 `articlesdumprecombine.files` 一致） / `be6459a05dcc56a391878fa0b58066a796013247` |
| 官方 URL | `https://dumps.wikimedia.org/zhwiki/20261201/zhwiki-20261201-pages-articles.xml.bz2`（与 `.../zhwiki/latest/...` 同内容） |
| 实际使用 URL | `https://ftp.acc.umu.se/mirror/wikimedia.org/dumps/zhwiki/20261201/zhwiki-20261201-pages-articles.xml.bz2`（Meta 列出的官方镜像；**官方直连实测只有 ~48 KB/s，6 连接并行 20s 仅 1.18MB**，3.47GB 不可行） |
| 下载结果 | 24 连接分块并行，**867 s，均速 4.0 MB/s**，`dl_par.py`（curl + Range + 分块重试 + 逐块 .done + md5 校验后 rename） |
| 许可 | CC BY-SA 4.0（Wikipedia） |
| 本地路径 | `/root/autodl-tmp/new_src/zhwiki_latest/zhwiki-20261201-pages-articles.xml.bz2` |

> 说明：任务允许"太大/不可用时用 HF `wikimedia/wikipedia` 的 `20231101.zh` parquet，但必须说明日期"。实测最新 dump 可下（镜像），所以**使用最新 2026-12-01 官方 run**，没有用 2023-11 HF parquet（它比既有已用旧 dump 还旧 3 年，若使用几乎全是旧内容）。既有旧 `zhwiki_clean` 的来源经查是 2026-11-05 令牌化的 `new4/zhwiki`（2026-12-04 由 `/root/_clean_zhwiki.py` 过滤），不是 HF 2023-11；解码旧 raw 可见 2026 年事件（"2026国际篮联名人堂" 等）也佐证这一点。

### 2.2 zh_edu（`opencsg/chinese-fineweb-edu-v2`，2 shards）

| 文件 | 大小 (B) | sha256（已校验 OK） | 行数 |
|---|---:|---|---:|
| `data/00000.parquet` | 973,012,217 | `4b70c1023a67fa93cef241b9f8662e435d990087cd6c73c266b1ee104affa73c` | 300,271 |
| `data/00001.parquet` | 972,126,163 | `c22c0693d52f2d4763fc3b1a8465365057ac7281f72a8defbc39ba2a8af4d9a2` | 300,271 |
| **合计** | **1,945,138,380** | 两片独立校验 OK | **600,542** |

- URL：`https://hf-mirror.com/datasets/opencsg/chinese-fineweb-edu-v2/resolve/main/data/00000.parquet`（同 `00001.parquet`）；HF 页面 `https://huggingface.co/datasets/opencsg/chinese-fineweb-edu-v2`；官方直连在此机不可达/超时，用 hf-mirror。
- 下载：8 连接 × 8MB 分块并行（`dl_par.py`，每片 116 块，单块失败自动重试），两片分别约 7 min（平均 ~2.2MB/s）；本地 `/root/autodl-tmp/new_src/zh_edu_v2/`。
- 抓取日期：**2026-12-21**（HF 仓库无逐文件发布日期字段；dataset card 声明 **apache-2.0**，并注明 v2 已 deprecated、推荐 V2.1；本轮按任务要求用 **v2**，不是 V2.1）。
- Schema：`text: string`、`score: double`、`__index__: int64`、`source: string`。
- 全量 census（两片）：字符 1,286,593,778，均值 2,144 字符/篇，p50=1,259，p90=3,765，p99=18,321；8 个上游来源（各片同分布）：

| source | 行数 | 占比 | 清洗前均分 score | 清洗保留 | 保留率 | clean 后均分 |
|---|---:|---:|---:|---:|---:|---:|
| IndustryCorpus2 | 152,650 | 25.4% | 0.7056 | 104,035 | 68.2% | 0.6892 |
| CCI3 | 111,982 | 18.6% | 0.6893 | 105,315 | 94.1% | 0.6907 |
| TeleChat | 90,850 | 15.1% | 0.6816 | 82,252 | 90.5% | 0.6825 |
| ChineseWebText | 73,104 | 12.2% | 0.6887 | 70,328 | 96.2% | 0.6897 |
| wanjuan | 69,144 | 11.5% | 0.7062 | 59,361 | 85.9% | 0.7053 |
| SkyPile | 62,052 | 10.3% | 0.6899 | 59,735 | 96.3% | 0.6905 |
| WuDao | 27,992 | 4.7% | 0.8382 | 25,509 | 91.1% | 0.8379 |
| MiChao | 12,768 | 2.1% | 0.6718 | 12,275 | 96.1% | 0.6720 |
| **合计** | **600,542** | 100% | **0.7008** | **518,810** | **86.39%** | **0.6974** |

（整片 score 直方图：0.60–0.93，p50≈0.68；v2 已按教育分数筛过，所以整体分数偏高。）

---

## 3. zhwiki：解析、清洗、去重

### 3.1 解析与清洗

- 输入 `pages-articles` XML：**4,994,721 个 `<page>`**；其中 `ns_other` **1,961,816**、`redirect` **1,464,414**、**ns0 非重定向条目 1,568,491**（4,994,721 − 1,961,816 − 1,464,414）。
- 清洗 `wiki_clean_v2.py`（保留段落/小节标题；`title + "\n" + body` 输出）：
  1. 去 HTML 注释、`<nowiki>` 保留字面文本；`<ref>/<references>/<gallery>/<math>/<score>/<syntaxhighlight>/<mapframe>…` 用**长度受限的配对扫描**（≤6000 字符）删除；
  2. **模板**：由内向外 `\{\{[^{}]*\}\}` 剥 20 轮，残余平衡嵌套用安全上下文栈式删除（**未闭合只删标记符号，不吞后文**）；**表格** `{|…|}` 用嵌套感知扫描删除；
  3. 内链 `[[target|label]]→label`、`[[target]]→target`（去 `#anchor`），File/Image/文件/檔案/Category/分类/跨语言/命名空间链接整条丢；外链 `[url label]→label`、裸 URL 删；
  4. `-{zh-hans:…;zh-hant:…}-` 语言变体取 `zh-hans/zh-cn` 优先（旧 cleaner 是直接删），标题行转纯文本行，粗斜体 `'` 标记删，魔术字 `__TOC__/__NOINDEX__` 等删，HTML 标签删，`html.unescape`；
  5. **尾段裁剪**：从第一个"参考文献/参考资料/参考来源/外部链接/延伸阅读/参见/注释/脚注/相关条目/参考书目…"标题起全部截掉（简体+繁体词表；含"参考文献与注释"等变体）；
  6. 列表前缀 `* # ; :` 去掉只留内容；表格/分类/默认排序残行删；空行折叠；最后 `polish_text`：去掉"模板/图片/链接挖空"留下的空/纯标点括号、`《》〈〉「」『』` 空壳、多余空格（CJK 两侧空格全部去掉）等。

**清洗器自测抓到的两个"吃正文" bug（已修复重跑，下面数字都是修复后）**：首版先删表格再删模板时，模板内 `|}}` 会被 `\|\}` 表格正则误吃 → 模板括号失衡 → 模板清理把余下全文吞掉（`电影` 只剩 91 字符、`中华人民共和国国旗` 剩 0、`哲学` 剩 1879 字符）；以及未闭合 `<ref>` 的 `.*?` 会跨数万字符吞到下一个 `</ref>`（`哲学` 从 25,634 字符掉到 3,020）。改成"模板先于表格 + 括号平衡器 + 长度受限于 6000 字符的 ref 扫描器"后，抽测：`哲学` 15,452 字符、`电影` 4,363、`中国历史` 62,408、`中華民國` 32,932、`中华人民共和国国旗` 9,111、`新疆` 13,867，均 KEEP。

### 3.2 stage1 质量门槛与 drop Top

阈值（`wiki_stage1.py`）：`len(clean) ≥ 250`；CJK 字符 ≥ 100 且 `cjk/(cjk+latin) ≥ 0.20`；`len ≤ 250,000`；无残模板/表格/链接标记超过 40；列表主导条件为"list_lines ≥ 12 且 list_ratio > 0.55 且非列表正文字符 < 700"；行重复率 ≤ 0.25；标题含"消歧义"、以"列表/列表"结尾、meta 维护/删除/关注度/侵权模板、disambig 模板、重定向、空文本全部剔除。

| drop reason | 篇数 |
|---|---:|
| `short_lt250`（clean 后 <250 字符） | **780,223** |
| `list_dominant`（列表主导、少正文） | 74,118 |
| `disambig`（消歧义模板） | 64,342 |
| `list_title`（标题为"…列表"） | 16,601 |
| `low_cjk`（CJK<100 或占比<0.20） | 7,422 |
| `meta_tag`（delete/afd/copyvio/notability/notchinese…） | 5,786 |
| `dup_lines`（行重复） | 492 |
| `bad_title` | 294 |
| （另：`ns_other` 1,961,816；`redirect` 1,464,414） | — |

- **stage1 保留 619,213 篇 / 887,075,662 字符**（占 ns0 非重定向条目 **39.48%**；平均 1,433 字符/篇）；pre-token **689,058,542**。
- 被拒的大头是短条目（约一半条目 clean 后不足 250 字符）、列表主导/纯列表标题、消歧义/重定向/meta。

### 3.3 与既有已用 wiki 的去重（核心）

参照（既有已用 wiki 全量 token-hash 索引，由本任务复用 CWT 代理已建的 `_cwt_build/old_index`，格式 = `blake2b-128( doc token bytes excl EOS )` 与 `blake2b-128( 前 128 token bytes )`，都是 16B）：
- `cpt_v17_mix/wiki`（8 shard，701,428,786 tok，**787,581 篇**）；
- `fixed2/new_encyclopedia_wiki2`（8 shard，1,394,822,064 tok，**1,187,765 篇**）；
- 旧 raw `zhwiki_clean`（36 shard，1,723,610,745 content tok，**1,589,323 篇**）；
- 另 `fixed6/new_wiki_k12` 中 zhwiki 部分也在 union（1,585,223 篇）；union 共 **60,646,372 篇**（含 V17 3,345,491 + fixed2 37,406,385 + old 19,894,496，含英文/代码等全 profile）。
- 比对的 hash 由 `pre` 文本（尾段已裁、未做最终空格 polish）tokenize 得到（与旧 raw 的 token 风格最接近的版本）。**我们的最终交付 token 则是在 `polish_text` 之后、带 `title\n` 前缀的 token**（所以交付 token 与"hash 比对用 token"并非逐字节相同；hash 只用于判重）。

**命中结果（对 619,213 篇 / 689,058,542 pre-tokens）**

| 参考 | full 命中篇数 | full 命中 pre-token | p128 命中篇数 | p128 命中 pre-token |
|---|---:|---:|---:|---:|
| `v17/wiki` | 5 | 1,456 | 114 | 123,647 |
| `fixed2/new_encyclopedia_wiki2` | 13 | 5,309 | 1,394 | 1,755,330 |
| 旧 raw `zhwiki_clean` | 21 | 6,653 | 1,426 | 1,764,691 |
| `fixed6/new_wiki_k12`（zhwiki 部分） | 13 | 5,309 | 1,384 | 1,749,693 |
| **union（去重后口径）** | **23 篇 / 7,137 tok** | | **另 1,412 篇 / 1,765,260 tok** | |

- **token 级 full+128 前缀合计只有约 1,435 篇 = 0.23% docs / 0.26% pre-token**。这**不是**因为新 dump 和旧料不重叠，而是**旧已用 bin 的文本旧 clean 管线（`_wiki_clean.clean_wiki`）与我们重清的结果 token 级不一致**：例如旧 clean 不处理 `-{…}-` 语言变体而是整段删（我们用 zh-hans）、旧 clean 对图片/模板挖空留的是"（ ）"而不做空括号清理、旧 clean 不裁参考文献尾段、链接两侧的空格处理也不一样。只要前 128 个 token 里有这样一处差异，前缀 hash 就不相等。
- **补充：首段归一化指纹去重**（`build_old_lead_index.py`）：对旧 raw `zhwiki_clean` 的每篇（只解码前 300 token）取"首个 **64 个 CJK/字母数字字符**"的 `blake2b-128` 建索引（1,589,323 条，1,356,288 个唯一值；旧 raw 自身有重复条目/同首段）。对新 clean 的每篇取同样指纹。**命中 548,150 篇 / 602,611,755 pre-tokens = 88.54% docs / 87.45% pre-token** → 这些是旧 dump 里已存在的同一篇文章（首段未变；正文通常也只是少量编辑），一律不进交付。
  - 稳健性：对 1,548 篇抽样试了"加强空格归一（去掉 CJK/标点两侧所有空格）后的 polished body token 对旧 union 的 p128"，也只 48/1,548=3.1%（`probe_polished_overlap2.py`）。说明 token 级对旧 bin 的敏感性天然不足，**首段字符指纹是必要的补充**。
- 三层去重后的保留（顺序：union full → union p128 → lead 指纹）：619,213 − 23 − 1,412 − 548,150 = **69,628 篇**。**若只按字面要求的"全文 + 128-token 前缀"去重、不查首段指纹，会留下 617,778 篇 / 687.29M pre-token，但其中 88.5% 是旧文章（首段未变），属于用重复凑量，未交付。**

### 3.4 交付前的残句二次过滤（template-gap）

在 320 篇保留样本抽查里发现：新 dump 中大量新创建的是**法国市镇 bot 小条目**——正文大量依赖信息框/模板取数字，模板删掉后变成残句，如"`面积，位于法国…`、`与接壤的市镇…包括：。`、`的时区为UTC+01:00…`、`的邮政编码为，INSEE市镇编码为。`、`人口 于时的人口数量为人。`"：320 篇里 79 篇（24.7%）这种 stub（但只占 3.6% token）。加二次过滤（`"包括：。" in body and ("的时区为" in body or "面积，" in body)`）：**丢 16,409 篇 / 2,807,226 最终口径 token**。过滤后 QA 320 篇中此类 0 篇；gap 标记（`包括：。` 等）≥3 的从 79 → 7 篇（2.2%，多为零星缺字，不影响成句）。

### 3.5 最终 zhwiki clean

- **53,219 篇 / 79,120,579 token（含 EOS）/ 79,067,360 content-token / 2 shards / 158,241,158 B**。
- 篇长（token，含 EOS）：p10 223 / p50 608 / p90 3,391 / mean 1,486.7 / max 111,787。
- 相对 ns0 非重定向条目：篇数保留 53,219 / 1,568,491 = **3.39%**；相对 stage1 clean：53,219 / 619,213 = **8.59%**。
- **距 0.3–0.6B 目标差 ~0.22–0.52B**：最新的 2026-12-01 dump 与旧已用的 2026-11-05 dump 只差约 1 个月，绝大多数（88.5%）质量合格文档是旧文章。新增部分 = 新创建条目 + 首段被改写的旧条目 + 少量旧管线未收但新管线收的好条目；**如实报告：0.079B token**。如果要把 2.5B CPT 填满，必须另找新料或等下一版 dump 的"新增/改写 diff"，本任务没有用重复/旧近重复来凑。

---

## 4. zh_edu：清洗、去重

### 4.1 清洗规则与 drop Top（`zh_edu_clean.py`，两片全量 600,542 行）

预处理 `preclean`：去控制字符/零宽、HTML 标签与实体、Markdown 图片 `![]()`/链接 `[x](url)`/粗体 `**`/标题 `#`、Markdown 表格行、只含符号/分隔线的行；统一空白、去空行。之后做特征与硬闸：

| 闸门 | 规则（简） | drop 篇数 | 占 600,542 |
|---|---|---:|---:|
| `low_chinese` | `cjk < 100` 或 `cjk/(cjk+latin) < 0.45` | **46,882** | 7.81% |
| `short` | clean 字符 < 300 | **12,490** | 2.08% |
| `nav_boilerplate` | NAV3≥3 或 (NAV3≥2 且 len<1500)（首页/当前位置/责任编辑/转载于如有侵权联系删除/ICP备/版权所有/关注我们…） | 5,903 | 0.98% |
| `template_farm` | TMPL≥2 或 (TMPL≥1 且 len<1200)（"小编为大家整理了…欢迎大家阅读/关注公众号/点击上方蓝字/建议收藏/免费资料/加群…"） | 5,200 | 0.87% |
| `ad_seo` | AD3≥2 或 (AD3≥1 且 len<1200)（立即购买/抢购/免费领取/咨询热线/加微信/长按识别/点击下载/下载APP/娱乐城/博彩/网盘/破解版/代写论文…高精度强 CTA 词表；"优惠/加盟/培训/一对一"等只算弱词不进闸） | 4,917 | 0.82% |
| `garble_moji` | U+FFFD≥2 或 mojibake 词（锛/鐨/鈥/銆/锟斤拷/…）≥2 或含控制字符 | 2,418 | 0.40% |
| `duplicate_internal` | 行重复率≥0.30 或句重复率≥0.35 | 2,059 | 0.34% |
| `seo_farm` | SEO3≥3 或 (SEO3≥2 且 len<1500) 或 (SEO3≥1 且 SEO1≥8)（相关推荐/排行榜/哪家好/多少钱/报价/联系电话/免费热线…） | 1,457 | 0.24% |
| `low_info_digits` | `cjk/nonspace<0.25` 或数字占比>0.30 | 311 | 0.05% |
| `toc_dump` | 纯页码/目录行占比≥0.5 且 ≥8 行 | 68 | 0.01% |
| `too_long` | >120,000 字符 | 25 | 0.00% |
| `low_entropy` | 字符 8-gram 唯一率<0.35 | 2 | 0.00% |
| **合计 drop** | | **81,732** | **13.61%** |
| **保留** | | **518,810** | **86.39%** |

- 清洗后保留 936,562,482 字符（原 1,286,593,778，保留 72.8% 字符）；两片都按 100k 文档一批做多进程清洗，之后**先按文档做确定性 shuffle**（seed 20261221）再 tokenize/去重，避免 cap 截断带来的来源顺序偏差（实测未触及 600M cap：最终 422.8M）。
- 小注：`IndustryCorpus2` 弃文档数最多（保留率 68.2%），几乎全是 `low_chinese`（43,953 篇；该源含大量英文论文/书籍，属"低中文"）；`wanjuan` 短页/导航也多；`WuDao` 的 `duplicate_internal` 938 篇。

### 4.2 与 V17 / cpt_extra / CWT / 新英文 / Reasoning / 新 wiki 去重

hash 同口径：`blake2b-128(doc tokens excl EOS)` 全文 + `blake2b-128(前 128 token bytes)`。目标索引：
- **既有已用 union**（V17 全 profile + fixed2 全 profile + old used 池，**60,646,372 篇**，同 `_cwt_build/old_index/union.*`）；
- **新料目标**（`build_new_target_index.py`，本任务重建，含最新 zhwiki 结果）：
  - `cpt_extra`（math + general/en + general/code）：516,305 篇 / 549,722,875 tok；
  - `cwt`（`cpt_new/cwt` 4 shard）：615,495 篇 / 249,280,397 tok；
  - `english`（`cpt_new/english` 5 shard）：226,836 篇 / 467,536,034 tok；
  - `reasoning`（`cpt_new/reasoning`）：62,824 篇 / 698,766,337 tok；
  - `zhwiki`（本任务交付 2 shard）：53,219 篇 / 79,067,360 content tok。
- 另做**新料内自去重**（seen full / seen p128 全局 set；先到先留，shuffle 后顺序随机）。

**去重命中（对 clean 518,810 篇 / 536,070,639 token）**

| 目标 | full 命中篇 / token | p128 命中篇 / token（含 full） |
|---|---:|---:|
| **既有已用 union** | **115,703 篇 / 84,682,117 tok**（22.3% docs / 15.80% tok） | 147,768 篇 / 112,776,335 tok（28.48% docs / 21.04% tok） |
| cpt_extra | 0 / 0 | 0 / 0 |
| cwt | 0 / 0 | 1 / 645 |
| english | 0 / 0 | 0 / 0 |
| reasoning | 0 / 0 | 0 / 0 |
| zhwiki（新） | 0 / 0 | 0 / 0 |
| 新料内自重复（先到先留） | 37 篇 / 34,376 tok | 另 442 篇 / 821,003 tok |

- 逐项 drop（依处理顺序，互斥）：`old_full` 115,703 篇（84,682,117 tok）→ `old_p128` 32,065 篇（28,094,218 tok）→ `self_full` 37 篇（34,376）→ `self_p128` 442 篇（821,003）→ `newtarget_p128` 1 篇（645）→ 短 token（<80）0 篇。**共 drop 148,248 篇（28.58%）/ 112.78M token（21.04%）加自重复 0.86M（0.16%）**。
- **保留 370,562 篇 / 422,808,842 tok（含 EOS）/ 422,438,280 content-token / 8 shard / 845,617,684 B**（clean→final token 保留 78.8%）。
- 各源 final（docs / tok incl EOS）：CCI3 65,562 / 92,622,738；IndustryCorpus2 66,850 / 86,409,610；TeleChat 70,514 / 82,132,590；ChineseWebText 60,183 / 60,625,348；wanjuan 46,355 / 36,768,294；SkyPile 39,117 / 36,679,169；WuDao 11,684 / 17,962,388；MiChao 10,297 / 9,608,705。
- 说明：V17 中 360M wiki / 160M mnbvc / 英文 / 代码等全 profile 都在 union 里，所以 union 命中即"与旧料重复"；`cpt_extra`/CWT/新英文/Reasoning/新 wiki 只在 p128 上命中 CWT 1 篇 645 token，其余 0 → **新料池之间基本互不重复**。

## 5. 抽检与质量审计（每源 320 篇整篇 + 20 条人工抽检）

方法：每源在**最终保留**的 token 文档里做 reservoir sampling（seed 20261221）抽 **320 篇整篇**（解码/原文来自 stage2 QA 采样，`_qa_<源>.json`），用 `qa_audit.py` 计算问题特征；再抽 20 条列在本节，供人工核读。drop 样例另存 `drop_samples.json`（第一版 1200 篇小样 + 全量 drop 抽样）。

### 5.1 zhwiki 320 篇

- 平均 1,925 字符 / 1,482 token；p50 767 字符 / 594 token；p90 4,102 字符 / 3,396 token。
- 问题比例（320 篇）：**残留模板/表格/链接/ref/Category 标记 0**；U+FFFD 0；控制字符 0；参考文献/外链/参见尾段提示 0；空括号 2（0.6%）；含 URL 1；重复行>5% 2；重复句>10% 1；`cjk_ratio<0.5` 22（6.9%，多为外文人名/物种名/列表条目）；字符<500 的 103（32.2%，短人物/车站/地理小条目，合规但信息量有限）；短行占比>0.5 88（27.5%，列表/年表类正文）；以句末标点结束 206（64.4%）；仍含强广告词 1 篇、SEO 词 1 篇、模板化词 1 篇（各 1/320，属残留风险）。
- 与旧 `zhwiki_clean` raw 审计（旧报告：26% 片段 markup 残留、70.2% 参考/外链标题、73.2% 尾段、37% 列表主导）对比：**markup/尾段已清零**；列表/短条目仍占一定比例（是 wiki 本身形态），建议按需配比。
- 残句二次过滤后 QA 中法国市镇模板 gap 0 篇；仍有 7 篇（2.2%）有零星缺数字残句（如"面积，位于…"仅 3 处；未进入模板挖空 stub）。
- 20 条抽检（`i` 为 320 篇 QA 样本内下标；摘录为正文前 ~150 字）：

（见 5.3 表）

### 5.2 zh_edu 320 篇

- 平均 2,132 字符 / 1,213 token；p50 1,448 字符 / 793 token；p90 3,800 字符 / 2,305 token。
- 问题比例（320 篇）：残留 `{{`/`[[`/`{|}` 等 1 篇（0.3%，弱模板字符，无成片）；U+FFFD 0；控制字符 0；空括号 6（1.9%）；含 URL 4（1.25%）；重复行>5% 4；重复句>10% 0；`cjk_ratio<0.5` 1；字符<500 16（5.0%）；短行占比>0.5 24；句末标点结束 220（68.8%，其余多为表格/列表/试题/标题结尾）；**残留强广告词 0**；残留导航/版权类 chrome（NAV3 词 ≥1）15 篇（4.7%）；残留 SEO 词（SEO3≥1）11 篇（3.4%）；残留模板/公众号话术 3 篇（0.9%）。score 均值 0.6907（与保留总体 0.6974 一致）；source 分布：IndustryCorpus2 62、CCI3 72、TeleChat 60、ChineseWebText 43、wanjuan 35、SkyPile 32、MiChao 8、WuDao 8（与保留总体比例大致相符）。
- 仍存在：少量"软广"（如医疗/金融/考研机构的科普文）、新闻通稿/校园活动、题库/答案卷、AI 拼接感文章。规则以高精度为主（ad/SEO/模板类总 drop 只有 1.9–2.0%），**宁可少杀不误杀**；更激进的清洗会进一步降低保留率。
- 误伤提示（drop 样例抽读）：`low_chinese` 里会误伤讲英语语法的中文文章（如"英语：什么是伴随状语"英文例句多，cjk_ratio<0.45）；`ad_seo` 有少量政策/学术长文因全篇采到"在线咨询/电话咨询"等被 drop；`nav_boilerplate` 会丢掉带"责任编辑/来源/如有侵权联系删除"的高质量转载长文。这些都是可解释的 trade-off；若更看重召回可把阈值调松（代码中的阈值集中在 `zh_edu_clean.py` 顶部）。
- 另：中文题库/答案卷（如"2019上半年试题分析与解答"）被 `low_entropy` 等规则命中或保留——若目标是"百科式"知识，可再加教育价值/去题库规则；本任务未加（避免过度清洗）。

### 5.3 20 条抽检

**zhwiki（20 条，均为最终保留；"⏎"=换行）**

| # | 条目标题 | ntok | chars | 摘录与简评 |
|---|---|---:|---:|---|
| 9 | 张复明 | 185 | 357 | 张复明，男，山西介休人，中华人民共和国政治人物…现任山西省政协副主席… ⏎ 人物小传；短但干净、无模板残句。 |
| 24 | 阿尔泰语言联盟 | 3328 | 4428 | 阿尔泰语言联盟或阿尔泰诸语，曾是一個假説性語系但是現已被証偽… ⏎ 长条目，术语/引文完整，零 markup。 |
| 27 | 牛街站 (北京市) | 322 | 499 | 牛街站是一个位于中国北京市西城区…属于北京地铁19号线的地铁车站… ⏎ 车站类小条目，结构清楚。 |
| 34 | 利奥·卡达诺夫 | 201 | 565 | 利奥·菲利普·卡达诺夫，美国物理学家…芝加哥大学… ⏎ 小传+出版物；短但可读。 |
| 36 | 博爾戈馬焦雷 | 426 | 487 | 博爾戈馬焦雷，是圣马力诺共和国9个市镇之一…总面积9.01 km²。总人口6871人… ⏎ 地理条目，数字保留（非挖空 stub）。 |
| 54 | 掸国 | 1497 | 2126 | 掸国…古音为浊塞音/d(j)an/，是中国东汉时期的一个域外古国… ⏎ 历史条目，段落完整。 |
| 67 | 中国共产党中央委员会政法委员会 | 4276 | 7338 | …中共中央政法委员会…是中共中央主管政法工作的职能部门… ⏎ 长条目，结构/标题正常。 |
| 76 | 点燃我，温暖你 | 194 | 275 | 《点燃我，温暖你》…2022年中国大陆青春爱情题材电视剧… ⏎ 影视短条目。 |
| 99 | 十三元 | 243 | 232 | 元韻是平水韻上平聲第十三韻… ⏎ 音韵学条目；短。 |
| 111 | 瑪格麗特·山額 | 705 | 823 | 瑪格麗特·希金斯·山額…美國控制生育運動領導人… ⏎ 人物条目。 |
| 119 | 吴百纳 | 1713 | 1870 | 吳百納女爵士…英國女性外交官… ⏎ 长条目。 |
| 120 | 2008年至2009年香港足總盃 | 971 | 888 | …香港足總盃第35屆賽事… ⏎ 体育条目。 |
| 135 | 米歇爾·巴尼耶 | 506 | 602 | 米歇爾‧巴尼耶，法国共和黨籍政治人物，曾任法国总理… ⏎ 人物。 |
| 222 | 日月潭水力電氣工事 | 3395 | 3741 | …是1930年代台灣最大的水力發電計畫… ⏎ 技术史长条目。 |
| 228 | 黃色艦隊 | 918 | 1018 | 黃色艦隊指因六日戰爭被困在蘇伊士運河的15艘船隻… ⏎ 历史。 |
| 257 | 嚴浩翔 | 1688 | 2631 | 严浩翔…中国男歌手、演员…时代少年团成员… ⏎ 娱乐人物（当前/近期条目之一）。 |
| 261 | 达古达楞格莱标 | 558 | 791 | 《达古达楞格莱标》是德昂族民间创世神话史诗… ⏎ 民族文化。 |
| 267 | 蔡其皓 | 1125 | 1187 | 蔡其皓，香港單車運動員… ⏎ 体育人物。 |
| 287 | 氢分子离子 | 423 | 639 | 氫分子離子，又称双氢离子，是最簡單的分子離子… ⏎ 化学。 |
| 315 | 颱風瑪娃 (2023年) | 2659 | 2837 | 颱風瑪娃…2023年太平洋颱風季第2個被命名的風暴… ⏎ 近期事件条目，正体现了本批"新"内容的来源。 |

**zh_edu（20 条）**

| # | source | score | ntok | chars | 摘录与简评 |
|---|---|---:|---:|---:|---|
| 9 | SkyPile | 0.688 | 448 | 631 | 种植食用菌时…施用药物…可促进出菇… ⏎ 农技科普；可读，尚有一点软文味。 |
| 24 | wanjuan | 0.714 | 522 | 959 | 第4版() ⏎ 专栏：科兹洛夫在纽约谈访美印象… ⏎ 老报纸语料，略带 OCR/分段噪声。 |
| 27 | MiChao | 0.604 | 230 | 418 | 法院审理认为，刘暖曦作为江歌的好友…应当承担相应的民事赔偿责任… ⏎ 法治新闻，311 短但完整。 |
| 34 | IndustryCorpus2 | 0.617 | 4142 | 6545 | "我有一个请求…" 傅斯年…四六事件… ⏎ 历史评论，第一人称/引号多。 |
| 36 | IndustryCorpus2 | 0.666 | 377 | 698 | 莫迪政府组成以来外交政策更加积极… ⏎ 国际评论。 |
| 54 | MiChao | 0.650 | 816 | 1398 | 新华社记者…智慧芳邻平台… ⏎ 基层治理新闻。 |
| 67 | TeleChat | 0.648 | 478 | 813 | 顾客是神马??-----认识顾客! ⏎ 营销培训课件；口语/问号多。 |
| 76 | TeleChat | 0.730 | 984 | 1658 | 水利是农业的命脉…永兴乡… ⏎ 基层总结/报告。 |
| 99 | SkyPile | 0.631 | 516 | 957 | 2021年5月12日…中国+中亚五国外长…声明… ⏎ 政策文件节选。 |
| 111 | SkyPile | 0.691 | 233 | 405 | 【大公报讯】…"慧眼"卫星…中子星… ⏎ 科普新闻，短。 |
| 119 | wanjuan | 0.660 | 152 | 311 | 【题文】…人大代表名额和选举问题的决定草案…这表明… ⏎ 公考选择题（A/B/C 选项），教育题库痕迹。 |
| 120 | MiChao | 0.662 | 411 | 677 | 光明网讯…天舟二号货运飞船…受控再入大气层… ⏎ 科技新闻。 |
| 135 | CCI3 | 0.622 | 1663 | 2920 | 汽车整车行业大数据分析…文 \| 阿尔法a… ⏎ 财经/行业分析，以段落为主；软文倾向需注意。 |
| 222 | ChineseWebText | 0.748 | 1226 | 1967 | 线性空间和线性算子…基底变换与转移矩阵… ⏎ 数学笔记，LaTeX 风格公式文本保留，质量好。 |
| 228 | CCI3 | 0.745 | 3736 | 6889 | 1.管理是人类社会普遍存在的…（题库：题干/选项） ⏎ 管理学题库，教育类但非段落文章。 |
| 257 | wanjuan | 0.675 | 453 | 907 | …第20个《职业病防治法》宣传周… ⏎ 科普宣传稿。 |
| 261 | SkyPile | 0.680 | 170 | 311 | 肝癌…肝细胞癌…RAF/MEK/ERK 信号通路… ⏎ 医学综述，术语/英文通路名多。 |
| 267 | TeleChat | 0.672 | 930 | 1681 | 以精神分析为典型代表的不少心理学流派… ⏎ 心理/育儿文章；作者观点强。 |
| 287 | wanjuan | 0.869 | 926 | 1767 | 【光明论坛】…中央一号文件…乡村文化振兴… ⏎ 评论文章，质量较高。 |
| 315 | ChineseWebText | 0.781 | 1677 | 3156 | 发展的另一面是中国制造业利润率整体偏低… ⏎ 经济分析，质量较高。 |

**drop 样例（各源 Top 类，节选）**
- zhwiki：`list_dominant` 军事学/信息科学；`disambig` 设计模式（"可以指…"列表）；`short_lt250` 中国计算机科学大事年表；`list_title` 操作系统列表；`meta_tag` HTML字符编码（Notability/Unreferenced 模板）；`low_cjk` Wiki之道；`dup_lines` 利昂内尔·若斯潘。
- zh_edu：`nav_boilerplate` "房屋租赁合同陷僵局…"（含来源/责任编辑/如有侵权…）；`template_farm` "公安和警察有什么区别？"（公众号关注话术）；`seo_farm` "村防汛应急预案范本（精选5篇）…小编整理…"；`ad_seo` "医养结合机构养老的资金困境及建议"（可能误伤）；`low_chinese` "英语：什么是伴随状语?"（误伤）；`garble_moji` 清华公共管理论坛报道（正文内有乱码）；`low_entropy` "2019上半年试题分析与解答"；`toc_dump` "巴金家中的历史…"；`too_long` "幼儿园读书心得10篇"。

---

## 6. EOS / 格式全量校验（`_verify_final.json`）

| profile | shards | tokens incl EOS | docs | EOS==docs | 末 token=EOS | 连续 EOS | token 0 数 | min/max token | bytes==tokens×2 | 与 stats 一致 |
|---|---:|---:|---:|---|---:|---:|---:|---|---|---|
| zhwiki | 2 | 79,120,579 | 53,219 | ✓ | ✓ | 0 | 0 | 1 / 65535 | ✓ | ✓ |
| zh_edu | 8 | 422,808,842 | 370,562 | ✓ | ✓ | 0 | 0 | 1 / 65535 | ✓ | ✓ |
| **合计** | **10** | **501,929,421** | **423,781** | ✓ | ✓ | 0 | 0 | 1 / 65535 | ✓ | ✓ |

每 shard 明细：
- zhwiki：`000` 60,000,404 tok / 35,729 docs / 120,000,808 B；`001` 19,120,175 tok / 17,490 docs / 38,240,350 B。
- zh_edu：`000..006` 各 ~60,000,xxx tok / 52,xxx docs / ~120,000,xxx B；`007` 2,803,556 tok / 2,390 docs / 5,607,112 B（逐项数值见 `manifest.json`）。

---

## 7. 口径与局限（务必连带结论使用）

1. **zhwiki 新增只有 0.079B token（含 EOS），远低于 0.3–0.6B 目标**。原因不是下载/解析失败，而是**旧已用 wiki_clean（2026-11-05 dump）已经覆盖了本次 clean 文档的 88.5%**（首段指纹）。这是最新 2026-12-01 dump 与旧 dump 只差一个月的必然结果。报告如实给数，没有用旧文章改写的近重复来凑；也没有退而用 2023-11 HF 快照（那会更旧）。
2. **token 级 hash 对 wiki 旧料不敏感（0.23%）**：绝不能用它得出"新旧 wiki 几乎不重叠"的结论。旧 raw 与新清洗文本在空格/语言变体/空括号/尾段等口径不同；必须叠加字符级首段指纹（本报告）或按标题/全文相似度。对其它 task 的 wiki 去重建议同此。
3. **zhwiki 新内容的形态**：主要是新创建的小条目（人物、车站、地理、赛事、近期事件）和少量旧条目首段改写；长条目仍有但占比小。`template-gap` 已去掉 ~16.4k 个法国市镇类模板挖空 stub（只占 token 的 ~3%）；余下 320 抽检里仍有 6.9% 的 `cjk_ratio<0.5`（拉丁名多）、32% 的短条目（<500 字符）和 1 篇带广告类词——不是"高知识密度大全"，作为低权重新料/时效补充更合适。
4. **zh_edu** 用 v2（card 已标 deprecated，推荐 v2.1）；洗净后 86.39% docs，去重后 **370,562 篇 / 0.4228B token**，达 0.3–0.6B 目标。与旧已用交集 **21.04% token / 28.48% docs**（全文 15.8% + 128 前缀额外 5.24%），与新料 CWT/英文/Reasoning/新 wiki 基本 0 交集。
5. zh_edu 清洗是**高精度优先**：ad/SEO/模板/导航类合计只 drop ~2%；抽样仍有 4.7% 带导航/版权 chrome、3.4% 带 SEO 词、0.9% 带模板话术、少量软广/新闻通稿/题库/答案卷；把阈值调严可提高干净度但会掉更多（且 `low_chinese` 会误伤英语教学类中文文章）。
6. 下载路径里保留了 `*.part.done` 小块目录（每块 8MB，断点标记），不影响结果；`zhwiki` 原始 3.47GB、zh_edu 原始 1.95GB 及中间 jsonl/shard 仍占 ~12G，可删。未训练、未改 checkpoint、未 commit。

---

## 8. 复现命令（002）

```bash
B=/root/autodl-tmp/corpus-knowledge-cpt/_enc_build
# 下载（或直接用已下好的 new_src 文件）：见 _enc_build/logs/zhwiki_dl.log / zh_edu_dl.log
# zhwiki
python $B/wiki_stage1.py        # ~854s, 48 worker: XML -> wiki_s1/kept_part-*.jsonl.gz + stage1_stats.json
python $B/wiki_stage2.py        # ~230s: pre hash/lead 去重 + 最终 polish + template_gap -> cpt_new/encyclopedia/zhwiki
# zh_edu
python $B/zh_edu_build.py clean     # ~624s, 64 worker -> edu_s1/kept_part-*.jsonl.gz + clean_stats.json
python $B/shuffle_kept.py          # 文档级 shuffle（seed 20261221）
python $B/zh_edu_build.py tokenize  # ~168s -> cpt_new/encyclopedia/zh_edu
# 目标 hash 索引（先跑一次 cpt_extra/cwt/english/reasoning；zhwiki 产出后再跑一次）
python $B/build_new_target_index.py
# 校验/审计/manifest
python $B/verify_final.py && python $B/qa_audit.py && python $B/build_manifest.py
```

关键中间产物：`$B/wiki_s1/{kept_part-*.jsonl.gz,stage1_stats.json,drop_samples.json}`、`$B/wiki_s2_qa_kept.json`、`$B/edu_s1/{kept_part-*,shuf/,clean_stats.json,drop_samples.json}`、`$B/edu_s2_qa_kept.json`、`$B/new_index/`、`$B/old_wiki_lead.npy`；日志在 `$B/logs/`。
