# corpus-65k 语料保险：真实数字、来源清单、重建步骤

> 为什么写这份：`README` / `训练报告` / `paper` 里的"**13.77B**"是从旧盘点抄的，
> 而 manifest 现在的数字是 **14.7669B**。差的那 **1.0B 在 `code` 那一路**（见 §一）。
> 数字一旦对外引用就会被追问，所以这份文档把"账"和"怎么重造"一次写清，并配一个可跑的核对脚本。

## 一、真实数字（2026-10-18 实测，不是回忆）

`python ops/check_corpus65k.py --manifest .../corpus-65k/manifest.json --root .../corpus-65k`：

| 项 | 值 |
|---|---|
| 路数 | **26** |
| train token | **14.7669B** |
| val token | 0.0060B（每路 2M，3 路有） |
| bin 合计 | **29.55 GB** ⇒ 反算 **14.7729B** token（uint16 = 2 字节/token），差 0.006B 正好是 val ✓ |
| 分词器 | `tokenizer65k/tokenizer.json`，vocab 65,536，EOS=1，md5 `d35c190f4e43d3ce8c15b1fb470ddb77`（实测一致 ✓） |

### 差的那 1.0B 在哪一路：**`code`**

| 路 | 文档（旧盘点） | manifest（现在） | 差 |
|---|---|---|---|
| `code` | 849,075,054（**0.849B**，占比 6.2%） | **1.8490B**（占比 12.5%） | **+1.000B** |
| zh | 7,001,610,515 | 7.0016B | 0 |
| en | 2,001,700,651 | 2.0017B | 0 |

⇒ **代码那一路后来补了 1.0B token**（源文件从 1 个变成 6 个：`codeparrot/github-code-clean` 的更多分片），
`docs/gpu-training/10B语料盘点.md` 那份是补之前的状态，后面所有文档都沿用了它的 13.77B。

按现在的 manifest，真实占比是：

| 路 | token | 占比 |
|---|---:|---:|
| `zh` 中文教育网页 | 7.0016B | 47.4% |
| `en` 英文教育网页 | 2.0017B | 13.6% |
| `code` GitHub 代码 | 1.8490B | 12.5% |
| 其余 23 路（novel/news/qa/med/wiki/ic2/*math*/tool…） | 3.9146B | 26.5% |

⚠️ manifest 里的 `caps` 字段（zh 3.5B / en 1.0B / code 0.5B）是**过期的构建参数快照**，
三路实际全部超过它 —— 它不能当台账用；真正的台账是每路的 `train_tokens` 与 `shards`。

## 二、来源清单（26 路，主干三路 + 23 个专业源）

| 路 | token | 来源 | 许可证 |
|---|---:|---|---|
| `zh` | 7.0016B | `opencsg/chinese-fineweb-edu-v2`（走到 `data/00025`，10 个源文件） | ODC-By |
| `en` | 2.0017B | `HuggingFaceFW/fineweb-edu` `sample/10BT`（2 个源文件） | ODC-By |
| `code` | 1.8490B | `codeparrot/github-code-clean`（6 个源文件） | 宽松许可仓库 |
| `novel` | 0.7022B | 小说语料 | 见 `docs/data.md` |
| `news` / `qa` / `qa2` / `forum` / `dialogue` | 0.457 / 0.311 / 0.212 / 0.113 / 0.250B | 新闻、问答、论坛、对话 | 逐源见 `docs/data.md` |
| `wiki-zh` / `wiki2` | 0.152 / 0.126B | 中文维基 / 二次清洗维基 | CC BY-SA |
| `med` / `med2` / `med3` | 0.079 / 0.106 / 0.009B | 医学 | 见 `docs/data.md` |
| `law` | 0.024B | 法律 | 见 `docs/data.md` |
| `classic` | 0.064B | 古籍 | 公共领域 |
| `ic2_lit` / `ic2_film` / `ic2_tech` / `ic2_news` / `ic2_code` | 0.404 / 0.203 / 0.202 / 0.088 / 0.062B | 内部清洗的五路（literature/film/tech/news/code） | 汇编 |
| `math` / `math2` / `mathwp` | 0.003 / 0.101 / 0.067B | 数学题 / 数学题加强 / 数学应用题 | 见 `docs/data.md` |
| `tool` / `tool2` | 0.073 / 0.107B | 工具调用（gsm8k/MATH-500/orca-math/glaive-hermes-when2call 等） | 逐源 |

逐源的下载地址与许可证以 `docs/data.md`、`docs/gpu-training/语料优化与补充方案.md` 为准
（**这两个文件没有被动过**，也没被删）。

## 三、重建步骤（真要重造时照这个顺序）

```bash
# 0) 依赖：HF 取数 + 清洗 + 切分脚本都在仓库 ops/ 与 data/
# 1) 抓取：只留 ≥200 字、单字符占比 ≤30%、中文档中文占比 ≥5%
python -m data.pipeline fetch --sources <源名> --out corpus-raw/<源>/    # 见 docs/running.md 的实际命令
# 2) 清洗：SimHash 整篇去重 + 样板行去噪 + 抽正文 + 跨文档行频去模板
python ops/_clean_shards.py --in corpus-raw/<源>/ --out corpus-clean/<源>/
# 3) 切分：mix65k 编码、uint16 落盘、按 profile 上限截断（2B token 一片）
python ops/_tok65k_shards2.py --profile <路名> --in corpus-clean/<源>/ --out corpus-65k/<路>/
python ops/_append_tok65k.py  --profile <路名>      # 追加式增补（不重切已有 bin）
# 4) 核对（**这一步不能省**）：字节数 ÷2 与 manifest 的 token 数必须对得上
python ops/check_corpus65k.py --manifest corpus-65k/manifest.json --root corpus-65k
```

三步的实测留存率（来自 `10B语料盘点.md`）：抓取 **91.0%** → 清洗（中文 **47.3%** / 代码 ~85% / 英文 ~100%）
→ 切分后中文每片 ≈0.27B token。

⚠️ **已知不可复现的一段**：最早那 10 个中文分片用了跨文档行频去模板（`_boiler.txt`），
之后补进来的几波只能做片内去模板，而 `_boiler.txt` 与那批 raw 分片**已经被删**
⇒ 「从 `corpus-raw/` 重跑跨文档去模板」这条路**不存在了**。重造只能改用统一口径，
并把这处差异写进清单（`10B语料盘点.md` 里已记录）。

## 四、2026-10-18 在**老盒子**上删掉的三份目录 —— 它们**不是** corpus-65k 的原料

| 目录 | 大小 | 实际归属 | 现在还需要吗 |
|---|---:|---|---|
| `corpus/mnbvc-big` | 26 GB | **人设线（336M 时代）的多域语料**，`corpus_version ea33494d0e6a`（见 `docs/persona-line.md`） | 不需要：人设线已在 `L6` 收官 |
| `corpus/wiki-330m` | 6.8 GB | **分词粒度线**的 L 档语料，`corpus_version 3b93269852cf`（见 `docs/engineering-roadmap.md`） | 不需要：分词线论文已完成 |
| `corpus/md-mix` | 4.7 GB | **分词粒度线 / CPT 实验**的语料（`docs/engineering-traps.md` 里那个"命名空间不同"的坑） | 不需要：同上 |

⚠️ **更正一处我自己的说法**：这三份曾被我说成"13B 语料的原料"，**这是错的**。
`corpus-65k` 的中文主干来自 `opencsg/chinese-fineweb-edu-v2`，与 MNBVC 无关
（`10B语料盘点.md` 明确写着"MNBVC 没下"）。它们属于另外两条**已收官**的实验线。

要恢复的话：`wiki-330m` 可由 `wikipedia-zh-dump` 重建（`docs/data.md` 记录：323.0M 训练字符 / 822.1M 字节 / **84 秒**）；
`mnbvc-big` 与 `md-mix` 需要重新下载/重新汇编，成本比前者高。

## 五、还没改的地方（待办）

`README.md` / `训练报告.md` / `paper/paper.tex` 里的 **13.77B** 与"代码 6.2%"仍是旧数，
本文件只把**真实账**立在这里。改文档要连带改：

- `README.md` 第 13、108 行；
- `训练报告.md` 第 15、104、112、179 行（含"遍数（13.77B）"那张表的分母）；
- `paper/paper.tex` 第 48、94、117、124、147、326 行 —— 其中第 124/147 行是**逐源占比表**，
  要按 manifest 重算百分比（code 从 0.849B → 1.849B 会把每一路的占比都压一点）。

按真实 14.77B 重算的敏感项：10B 预算的遍数从 **0.73** 降到 **0.68**；代码占比从 6.2% 升到 **12.5%**。
