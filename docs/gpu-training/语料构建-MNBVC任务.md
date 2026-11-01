# 简报：① MNBVC 可行性 + 多域语料 ② 大模型分档预算 ③ K-12 三域 fertility

> 全程 CPU + 网络，**没有用 GPU、没有连远程主机**。**没有 commit、没有 push**。
> 所有数字由脚本现算，产物与生产者见各节末尾。

> **2026-10-23 追记（不回溯改写本文）**：本文是 MNBVC 的**可行性/预算**简报，产物是
> `corpus/mnbvc-big`。**从零重训实际用的不是这份语料**，而是另一台机器上的 `corpus-65k`
> （40 profile / 14.767B token）+ 自己清洗的 `chinese-fineweb-edu-v2`（3.049B）。
> 那一轮的按文体分判据、跨集 MinHash 去重、以及「同一个指标不能量所有文体」的实测代价，
> 记在 [README 2026-10-23 块](../../README.md#2026-10-23--续训救援的失败与从零训练的重启)
> 与 [PROVENANCE §3](../../docs/sessions/PROVENANCE.md) 里。**本文的 MNBVC 留存率仍然有效**，
> 但它不是本轮预训练语料的来源。

---

## 一、MNBVC

### 1.1 现有抽取器 `data/mnbvc.py` 支持什么（读代码 + 逐域实测）

`extract_text()` 只认**三种**记录家族：

| 家族 | 判据 | 实测命中的域 |
|---|---|---|
| 段落列表 | `record["段落"]` 是 `[{"内容","是否重复","md5"},…]` | wiki / book / news |
| 纯文本 | `record["text"]` 是字符串 | code / gov / academic_paper |
| 嵌套 JSON | `record["text"]` 是**一段 JSON 字符串**，里面才是段列表 | co_ann_report（金融/公司年报） |

抽取本身带它自带的去重标注（文件级 `是否重复文件`、段落级 `是否重复`/`是否跨文件重复`/`md5`），
并按段落 `md5` 做**跨域**去重。`--per-domain-chars` 是必需的（`finance` 平均 169,894 字符/篇，
`news` 只有 826 —— 差 206 倍，按篇混合会让大文档域淹没其余域）。

### 1.2 实际拿到什么（hf-mirror.com，实测）

镜像上 `liwu/MNBVC` 共 **24,127 个文件 / 3,775,755,413,956 B = 3516.45 GiB**。本次每域取**最小可用切片**：

| 域 | 镜像文件数 | 镜像 GiB | 本次下载 | 全量下载（按实测速率） | schema | 全片条数 | 可用条数 | 字/篇 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| wiki | 102 | 14.19 | 44.1 MB | 6.9 h | 段落列表 | 5,840 | 5,838 | 8,636 |
| book | 14 | 1.82 | 46.0 MB | 0.9 h | 段落列表 | 12,932 | 12,889 | 2,754 |
| news | 13 | 2.16 | 25.8 MB | 1.1 h | 段落列表 | 20,801 | 17,963 | 826 |
| co_ann_report | 50 | 6.24 | 95.3 MB | 3.0 h | 嵌套 JSON | 555 | 555 | 169,894 |
| gov | 2 | 0.40 | 13.2 MB | 0.2 h | 纯文本 | 1,537 | 1,514 | 8,650 |
| **math** | 3 | 3.00 | 17.2 MB | 1.5 h | **不支持** | 7,885 | **0** | 0 |
| academic_paper | 3222 | 413.25 | 7.7 MB | 8.4 天 | 纯文本 | 401 | 397 | 59,077 |
| **law** | 1366 | 180.31 | 9.4 MB | 3.7 天 | **不支持** | 8,698 | **0** | 0 |
| code | 16812 | 2107.73 | 9.5 MB | 42.7 天 | 纯文本 | 21,072 | 21,029 | 23,410 |

下载实测：9 个切片 **281,207,302 B / 384.7 s = 0.731 MB/s**（其中 book 命中本地缓存，
排除后 **232,929,961 B / 379.3 s = 0.614 MB/s**，上表「全量下载」用的是后者）。
解压+解析速率 1.6–43.2 MB/s（`code`/`co_ann_report` 最快，`math`/`law` 最慢）。

**⚠️ 两个域拿不到 —— 不是被墙，是抽取器不支持。** `law` 的正文在顶层 `详情`（`{分卷名, 案件id, 详情}`）、
`math` 的在 `回复`（`{ID, 主题, 元数据, 回复, 时间, 来源}`），两者都不匹配上表三种家族，
`extract_text` 返回空串，`build` 于是把它们**静默跳过**（stderr 里连一行「贡献 0 篇」都没有）。
我用一个仓库外的 adapter 原型把「丢了多少」量了出来：

- `law`：8,698 条 → **8,570 篇 / 12,370,605 字符**（现有抽取器：0 篇）
- `math`：7,885 条 → **7,885 篇 / 32,127,665 字符**（现有抽取器：0 篇）

合计 **44.5M 字符**就这么丢了，和本趟建出的语料（57.3M 字符）同一量级。
修法很小（在 `extract_text` 里加两个家族：顶层 `详情`；`主题`+`回复[].回复`），但
**`data/mnbvc.py` 是仓库源码，本趟按纪律没改** —— 留给统一提交那一次决定。

### 1.3 建出的语料与链路是否打通

**打通了。** 七个抽取器支持的域，走既有 CLI，一次跑通：

```
corpus/md-mix-slice     corpus_version = 361db26e9943
  16,379 篇 / 57,335,896 字符 / 113,950,072 字节（构建 181.8 s）
  7 域各带 8e6 字符配额：academic_paper 9,344,968 / book 8,004,076 / co_ann_report 8,023,447
  / code 8,009,089 / gov 8,074,242 / news 8,000,475 / wiki 8,000,238
tokenize 产物（复用 wiki 的 char 分词器，按仓库既有命名）
  char-of-wiki330m      57,368,648 token / 113,982,824 B = 1.9868 B/token
```

⚠️ 顺手记一条**踩过的坑**：上一轮建 md-mix 时 `--domains` 写的是 `finance` 与 `paper`，
而镜像上的目录名是 `co_ann_report` 与 `academic_paper` —— 名字不匹配的域会被
`domain_dirs` 过滤**静默丢掉**，日志里只说「8 个域」，实际只建了 6 个。
本趟用的是真实目录名。

对照：同一批分词器下 `char` 的 B/token 在 mixed 语料上是 **1.9868**，在纯 wiki 上是 **2.5438**
—— 混排域 ASCII 占比更高，字符级分词每 token 覆盖的字节更少，这与 K-12 那节的结论同向。

### 1.4 磁盘 / 时间 / 许可

- 磁盘（实测）：C 42.8 GiB、D 131.0 GiB、E 342.6 GiB 可用。
  **本趟 9 个域的全量是 2729.10 GiB，三块盘都装不下**；单是 `code` 一个域就 2107.73 GiB。
  本趟只落了 281 MB 压缩包 + 114 MB 语料，没有塞爆风险。
- 时间：全量 9 域按实测速率 **55.23 天**（`code` 一个域 42.66 天）。
  只取小域（wiki+book+news+gov+co_ann_report+math）≈ 12.7 h，这才是可操作的量级。
- 许可：数据集卡片声明 **MIT**，但它聚合的是混合来源（判决文书、公司年报、GitHub 代码、新闻）。
  登记表里 `redistributable=False` 是对的 —— 我们只取用、不转发。`corpus/` 本身在 `.gitignore` 里。

---

## 二、大模型分档预算（**锚在实测吞吐上，不是理论外推**）

### 2.1 实测锚（唯一来源：`research/results/pilot-l.jsonl` 的 18 个 run）

| 量 | 值 |
|---|---|
| run 数 / 每 run token | 18（6 分词器 × 3 seed） / 1,998,848,000（全部相同） |
| 墙钟 `wall_s` | min **3.3328 h** · median **3.3785 h** · **mean 3.4042 h** · max **3.5904 h** |
| tokens/s | min 154,644 · median **164,345** · max 166,596 |
| 每 token FLOPs | 1.541188e18 ÷ 1.998848e9 = **771.04 MFLOPs/token** |
| 实测有效算力 | **125.8 TFLOPS**（1.541188e18 ÷ 12,255.1 s） |

⚠️ **`gpu_hours_est` 不是观测量。** 账本里 18 个 run 的 `gpu_hours_est` 全是 3.2432 —— 它是
`FLOPs ÷ 配置里的 assumed_tflops(132.0)`，**不是**墙钟。真实墙钟均值 3.4042 h 比它高 **4.9%**；
实测算力 125.8 TFLOPS 比假设值 132 低 **4.7%**。所有卡时/费用我都用实测锚重算。

### 2.2 分档表

配置用 head_dim=64、ctx=1024、vocab_pad=32000 在 (n_layer, n_embd) 网格上搜，
并约束深宽比 ∈[40,88]（不约束会搜出 58 层/d=576 与 8 层/d=1120 这种极端形状，
跨档比较就不再是比较规模）。Chinchilla 口径 = 20 token/参数。费用 = A800 **¥5.59/卡时**（实测租价）。

| 档 | 形状 | 总参数 | Chinchilla token | 卡时/run | **单卡天数/run** | ¥/run | 全量臂 18 run | 全量臂单卡 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pilot-l`（实测参考） | 12L/d=768 | 110.4M | 1.999B（实跑） | **3.4042**(实测) | **0.14** | ¥19 | 61.3 卡时 | 2.55 天 |
| **250M** | 20L/d=960 | 253.1M (+1.26%) | 5.063B | 19.55 | **0.81** | ¥109 | 351.9 卡时 | **14.66 天** |
| **500M** | 26L/d=1216 | 501.9M (+0.38%) | 10.038B | 75.19 | **3.13** | ¥420 | 1,353.4 卡时 / ¥7,565 | **56.39 天** |
| **1B** | 26L/d=1728 | 989.3M (+1.07%) | 19.786B | 282.95 | **11.79** | ¥1,582 | 5,093.0 卡时 / ¥28,470 | **212.21 天** |
| `repo-XL`（仓库自己的档） | 24L/d=1024 | 336.1M | 6.72B | 34.32 | 1.43 | ¥192 | 617.8 卡时 | 25.74 天 |
| `repo-1B`（仓库自己的档） | 36L/d=1536 | 1070.7M | 21.41B | 335.39 | 13.97 | ¥1,875 | 6,037.0 卡时 | 251.5 天 |

吞吐假设的影响：另两个场景给出的是同表的上/下界 —— 用仓库假设值 `ASSUMED_TFLOPS['1B']=216`
（**纯假设，无任何实测支撑**）时 1B 单 run 从 11.79 天降到 6.87 天；按实测跨 seed 最坏墙钟
（3.5904/3.4042）只涨 5.5%。**这两个数之间的差就是「这条结论对吞吐假设的敏感度」。**

**⚠️ 现实约束（已写进产物 `constraints`）**
- **A800 只有 1 张**（`docs/runbook-pilot.md`：`[env] CUDA 可用：1 张卡 [NVIDIA A800 80GB PCIe]`）。
  上表「单卡」列是唯一可执行的列。
- **4×5090 不能当算力池**：已关机，且 bf16 跨机偏差折算 **+0.0231 BPB**，是最小可争效应
  （0.0019 BPB）的 **12.2 倍**；5090 的 bf16 相对它自己的 fp32 偏 +1.8964%，A800 只偏 +0.1666%。
- 卡时与费用**与卡数无关**，只有墙钟随卡数下降。租 8 张卡跑 1B 全量臂：钱一样是 ¥28,470，
  墙钟从 212 天缩到 26.5 天。**「能不能按时交」和「要花多少钱」是两个独立的决定。**
- 「争抢下 ~5.4 h」这一条：我在 `research/results/*.jsonl`、`_dsh_gpu/**/*.jsonl` 与
  `docs/` 里**都没找到**对应产物（18 个 run 的 max 是 3.5904 h）。它只作为上界场景入表，
  不作为点估计，产物里也标了 `in_repo_artifact: false`。

### 2.3 关键未知数

1. **显存够不够** —— 实测分项（batch 32、ctx 1024、朴素 fp32 上采样的 CE）：
   250M **27.6 GiB** / 500M **40.4 GiB** / 1B **57.4 GiB**，主项都是**逐层激活**。
   三档在 80 GB 上都装得下，1B 只剩 22 GiB 余量。**不需要梯度累积或分片**；
   若换融合/分块 CE，logits 一项还能再降约 4/5。
2. **文本够不够 —— 这才是真正的约束。** Chinchilla 预算 ÷ 现有主语料（wiki-330m = 3.300e8 字符）：

   | 档 | `char` 需要 | 是现有语料的 | `bpe-32000` 需要 | 是现有语料的 |
   |---|---:|---:|---:|---:|
   | 250M | 5.06B 字符 | ×15.3 | 3.23B 字符 | ×9.8 |
   | 500M | 10.04B 字符 | ×30.4 | 6.40B 字符 | ×19.4 |
   | 1B | 19.79B 字符 | ×60.0 | 12.62B 字符 | ×38.2 |

   在 wiki-330m 上按 Chinchilla 跑 1B，`char` 要 **61.3 个 epoch**、`bpe-32000` **96.1 个 epoch**
   —— 远超 ≤10 epoch 的场馆惯例。**算力买得到，文本买不到。**

### 2.4 ⚠️ 「换粒度更便宜」这一条要改口径

任务里的 ⚠️ 说「字符级 vs BPE 在同等 token 预算下有效上下文差约 4 倍（BPE 每 token 覆盖约 4 字符）」。
用仓库自己的 `compression-330m.json`（实测）逐条对：

| 粒度 | B/token | **字符/token** | 同预算下覆盖的字符（相对 `char`） |
|---|---:|---:|---:|
| `byte` | 1.000 | **0.391** | 0.391× |
| `char` | 2.559 | **1.000** | 1.000× |
| `bpe-4000` | 2.962 | 1.158 | 1.158× |
| `bpe-8000` | 3.347 | 1.308 | 1.308× |
| `bpe-16000` | 3.686 | 1.441 | 1.441× |
| `bpe-32000` | 4.011 | **1.568** | 1.568× |

- **`char` → `bpe-32000` 只买到 1.57 倍**，不是 4 倍。4.011 是**字节**/token，在中文里
  2.559 字节 = 1 个字符，所以「4」不是「4 个字符」。
- **4 倍确实存在，但它属于另一对：`byte` → `bpe-32000` = 1.568 / 0.391 = 4.01 倍。**
  在 ctx=1024 下：`byte` 看得到 400 个字符，`bpe-32000` 看得到 1,606 个。

结论修正：**「不加参数、先换粒度」能省的钱，对 `char→BPE` 只有 1.57×（GPU 侧还因为
嵌入表变大而略贵）；真正值 4× 的那一步是 `byte→BPE`，而 `byte` 本来就不是候选。**

### 2.5 结论：性价比最高的下一档

**推荐：250M 档，且先缩分词器集合；1B 档现在不能动。**

理由（全部来自上表的实测数）：
1. **1B 不是「十天量级」，是「十天量级的一个 run」。** 单卡一个 1B run = **11.79 天**；
   全量臂 18 run = **212.21 天 / ¥28,470**。差 21 倍。
2. **250M 是唯一单卡能在一到两周内出全量臂的档**：18 run = 14.66 天 / ¥1,967。
   若只跑真正要争的那几个分词器（`char` / `bpe-16000` / `bpe-32000` × 3 seed = 9 run）
   ≈ **7.3 天 / ¥984**，正好落在「十天量级」内，且直接回答「排序在 2.3× 参数上还在不在」。
3. **但 250M 的前置条件是先解决文本**：Chinchilla 要 5.06B 字符（`char`），是现有语料的
   **15.3 倍**。MNBVC 是唯一现成的路（§一），而它的 `wiki` 域只要 6.9 h 就能下完
   —— 建议的顺序是「先把 MNBVC 的 wiki+book+news+gov+co_ann_report 下下来扩语料（约 12.7 h），
   再开 250M」，而不是先开训练。
4. **比「加档」更便宜的三个动作（都不需要新卡时）**：
   ① 把 `normalize` 版本差异从限定变成不变量（§三.4，K-12 列本身已经 0.000%）；
   ② 用 MNBVC 的 7 域扩语料，把「域稳健性」从 1 域变成 7 域；
   ③ 把 §2.4 的粒度口径改正 —— 它直接影响「要不要加参数」这个决定的输入。

---

## 三、K-12 三域 fertility

### 3.1 并排表（B/token，越大越粗）

| tokenizer | vocab | wiki | code | **k12** | code_raw |
|---|---:|---:|---:|---:|---:|
| `bpe-32000` | 32,000 | 3.9934 | 1.6670 | **3.3530** | 1.6603 |
| `bpe-16000` | 16,000 | 3.6679 | 1.5657 | **3.1102** | 1.5609 |
| `bpe-8000` | 8,000 | 3.3241 | 1.4581 | **2.8595** | 1.4552 |
| `entropybpe-16000` | 16,000 | 3.1478 | 1.3490 | **2.7725** | 1.3477 |
| `bpe-4000` | 4,000 | 2.9434 | 1.3609 | **2.5627** | 1.3591 |
| `char` | 23,316 | 2.5438 | 1.0479 | **2.3765** | 1.0523 |
| `subchar` | 26,133 | 1.0517 | ✗ | **✗** | ✗ |
| `byte` | 257 | 1.0000 | 1.0000 | **1.0000** | 1.0000 |

语料自身的性质（与分词器无关）：wiki 2.5438 B/字符、**k12 2.3765 B/字符**、code 1.0479 B/字符。
K-12 处在两者之间 —— 它确实是第三种文本。

### 3.2 直接回答

**问：K-12 上的名次和 wiki、代码一致吗？**
- **`wiki` vs `k12`：7 个共有分词器，名次完全相同。** 这是第二次「换域名次没变」。
- **`wiki` vs `code` / `code_raw`：不同**，且只有一对：
  `entropybpe-16000` 与 `bpe-4000` 互换（wiki 上 entropybpe 更粗，code 上 bpe-4000 更粗）。

**问：哪些配对的间距在混排域被压到刀刃？**

| 相邻对 | wiki | code | **k12** | code_raw |
|---|---:|---:|---:|---:|
| `bpe-32000` > `bpe-16000` | 8.87% | 6.47% | 7.81% | 6.37% |
| `bpe-16000` > `bpe-8000` | 10.34% | 7.38% | **8.76%** | 7.26% |
| `bpe-8000` > `entropybpe-16000` | 5.60% | 8.09% | **3.14%** ← 最小 | 7.98% |
| `entropybpe-16000` > `bpe-4000` | 6.95% | **−0.87%** ← 翻位 | 8.19% | **−0.84%** ← 翻位 |
| `bpe-4000` > `char` | 15.71% | 29.87% | 7.83% | 29.15% |

- K-12 上最小间距 = **3.14%**（`bpe-8000` vs `entropybpe-16000`），是 wiki 同一对的 **56%**。
  这是混排域被压薄的那一对，**但不是翻位**。
- code 上最小间距 = **0.88%**，就是翻位那一对。
- 跨域看：`bpe-4000 > char` 在 code 上是 29.9%，在 k12 上只有 **7.8%** —— K-12 把
  「粗粒度 BPE 相对字符级的倍数」从近 1.3 倍压到 1.08 倍（因为课文里汉字占比接近 wiki）。

**问：`subchar` 的「汉字专属」优势在混排域被稀释到什么程度？**
- **不是被稀释，是直接失效**：`subchar` 的词表是**封闭字符集**，在 `code`/`code_raw`/`k12`
  三列上**整片抛 `KeyError`，跑不出任何数**。K-12 里它有 **2,881 种 / 75,976 次**词表外字符
  （占语料 **0.818%**），前几名是 PUA（`U+F022`×4,167、`U+F040`×3,390、`U+F049`×3,232…）。
- 对照 `char`：同样这 75,976 个字（**0.8181%**）退化成 `<unk>`（0 字节 token），
  字节缺口 213,401 —— **静默降级**。`code` 上只有 18 个 `<unk>`（0.0089%）。
- 逐符号看：108 个探针字符里 `subchar` 只有 **103** 个是 1 个 token（差的 5 个是全角
  `＋ － ＝ （ ，`），`char` 是 **108/108**。**它在非汉字符号上没有任何优势。**

**⚠️ 顺带发现（语料质量）**：K-12 语料含 **85 种 / 38,327 次 PUA 私有区字符（U+E000–U+F8FF）
= 0.413%**，是 PDF 抽文本的字体残留。它同时是 `char` 的 `<unk>` 与 `subchar` 的 `KeyError` 的来源。
这 0.818% 的 OOV 值得在 K-12 语料那一节的 limitation 里写明。

### 3.3 数学符号与阿拉伯数字（混排域独有的角度）

单字符 = 几个 token（`1` 加粗表示该分词器把这个符号收成了单独一个 token）：

| 符号 | 语料出现（全语料） | bpe-16000 | bpe-32000 | bpe-4000 | bpe-8000 | byte | char | entropybpe | subchar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `+` | 4,324 | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** |
| `-` | 11,577 | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** |
| `×` | 4,693 | **1** | **1** | 2 | **1** | 2 | **1** | **1** | **1** |
| `÷` | 1,695 | 2 | 2 | 2 | 2 | 2 | **1** | 2 | **1** |
| `=` | 5,968 | **1** | **1** | **1** | **1** | **1** | **1** | **1** | **1** |
| `∫` | **0** | 2 | 2 | 3 | 2 | 3 | **1** | 2 | **1** |
| `π` | 411 | 2 | **1** | 2 | 2 | 2 | **1** | **1** | **1** |
| `≤` | 161 | 3 | 2 | 3 | 3 | 3 | **1** | 2 | **1** |
| `√` | 172 | 2 | 2 | 3 | 2 | 3 | **1** | 2 | **1** |
| `²` | **0** | 2 | **1** | 2 | 2 | 2 | **1** | **1** | **1** |
| `α` | 628 | **1** | **1** | 2 | **1** | 2 | **1** | **1** | **1** |
| `（` | 37,220 | **1** | **1** | **1** | **1** | 3 | **1** | **1** | 3 |
| `。` | 140,608 | **1** | **1** | **1** | **1** | 3 | **1** | **1** | **1** |

读法：
- **常用算符（`+ - =`）所有 BPE 都已经收成 1 个 token**；`×` 除 `bpe-4000`/`byte` 外也是 1 个。
- **`÷ ∫ √ ≤` 只有 `char` 与 `subchar` 稳定做到 1 个 token**（它们是「一个字符一个 token」，
  所以这是**定义使然**，不是学出来的）。BPE 要 2–3 个，`byte` 在 ASCII 符号上 1 个、
  在汉字上 3 个。
- **`∫` 与 `²` 在 K-12 语料里一次都没出现**（全语料计数 0），所以它们那几格是**词表事实**，
  不是语料统计。

数字：

| 字面量 | bpe-16000 | bpe-32000 | bpe-4000 | bpe-8000 | byte | char | entropybpe | subchar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `7` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `42` | 1 | 1 | 1 | 1 | 2 | 2 | 2 | 2 |
| `365` | 2 | 1 | 2 | 2 | 3 | 3 | 3 | 3 |
| `2026` | 2 | 2 | 2 | 2 | 4 | 4 | 3 | 4 |
| `12345` | 2 | 2 | 3 | 3 | 5 | 5 | 4 | 5 |
| `987654321` | 5 | 5 | 6 | 5 | 9 | 9 | 8 | 9 |
| `1000000000` | 4 | 3 | 5 | 4 | 10 | 10 | 4 | 10 |

语料自带的 **8,238 个数字串**上，每位数几个 token 的均值：
`bpe-32000` **0.8496** < `bpe-16000` 0.8688 < `bpe-8000` 0.8771 < `bpe-4000` 0.9024
< `entropybpe` 1.0000 = `char` 1.0000 < `subchar` 1.0020 < `byte` 1.0268。

而**整条式子**上名次会变（这是混排域最反直觉的一条）：

| 表达式 | bpe-16000 | bpe-32000 | bpe-4000 | bpe-8000 | byte | char | entropybpe | subchar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `π≈3.14` | 8 | 6 | 8 | 8 | 9 | **6** | 7 | 6 |
| `a²+b²=c²` | 11 | **8** | 11 | 11 | 11 | **8** | **8** | **8** |
| `∫₀¹x²dx` | 12 | 11 | 13 | 12 | 13 | **7** | 11 | **7** |
| `−3<x≤7` | 8 | 7 | 10 | 8 | 10 | **6** | 7 | **6** |
| `√2≈1.414` | 10 | 9 | 11 | 10 | 12 | **8** | 10 | **8** |
| `100%` | **2** | **2** | **2** | **2** | 4 | 4 | 3 | 4 |

**一句话**：短数字与常用算符上 BPE 赢；一旦出现 `∫ ≤ √ ² ≈` 这类生僻符号，
`char`/`subchar` 反而最省 —— 因为它们不需要为这些符号学 merge 规则。
`100%` 是反向的例子（BPE 把「100」+「%」合并得很好）。

### 3.4 ⚠️ normalize 版本限定（这一条不写清，上面的对比就不成立）

三份语料**不是同一版 `normalize()` 建的**：`wiki-330m/raw` 落盘于 **2026-09-30**、
`code`（上一轮 `corpus/notes-code`）建在 **2026-10-04 20:26 之前**，都早于修复提交
`b88e9b0`（**2026-10-04 22:17**）；`k12-mix`（2026-10-05）建在修复**之后**。
旧版 `_MULTI_SPACE.sub(" ", text)` 是全文替换，行首的 4 个空格缩进被压成 1 个。

我把旧版从 git 现场取出来（`git show b88e9b0^:data/pipeline.py`，源 sha1 `3dd92c82a477`），
对**同一段文本**分两版各测一遍：

| 源文本 | 行数 | 两版输出不同的行 | token 数变化（8 个分词器 min→max） | **B/token 变化** |
|---|---:|---:|---|---:|
| `k12_val`（K-12 留出片 20 万字符） | 13,748 | **0** | +0.000% → +0.000% | **+0.000% → +0.000%** |
| `wiki_val`（wiki 留出片 20 万字符） | 5,945 | **0** | +0.000% → +0.000% | +0.000% → +0.000% |
| `code_raw`（未规范化的 12 个代码块文件） | 8,108 | **4,821（59.5%）** | −28.004% → −18.785% | **+0.000%(byte) → +12.804%** |

**结论（口径限定）**
1. **K-12 这一列与 normalize 版本无关**：两版在 13,748 行上输出**逐字节相同**，
   8 个分词器的 B/token 差 **+0.000%**。课文没有行首缩进，`_MULTI_SPACE` 压不到东西。
   ⇒ **`wiki` ↔ `k12` 的对比是干净的。**
2. **`code` 这一列受影响很大**（B/token 差 1.1%–12.8%），而且**这一趟的 `code` 列是我在本地用
   修复后的代码重建的**（原机器上的 `corpus/notes-code` 已不可达）。
3. **`wiki` 列无法回溯重算**：它的落盘文本本身已是旧版输出，是**两版 normalize 的共同不动点**
   （实测 0 行不同）。修复提交自己量过纯散文为 **+0.00%**，所以它也不该动。
4. **上一轮产物被逐位复现了**，所以「口径可比」不是一句话：

   | 列 | 分词器 | 旧产物 | 本趟 | 相对差 |
   |---|---|---:|---:|---:|
   | `code_raw` | `bpe-4000` / `bpe-32000` / `char` / `entropybpe` | 1.3591 / 1.6603 / 1.0523 / 1.3477 | 同左 | **0.000%** |
   | `code`（旧） | `bpe-4000` / `bpe-32000` / `char` / `entropybpe` | 1.4401 / 1.8810 / 1.0596 / 1.4589 | 1.4398 / 1.8808 / 1.0595 / 1.4592 | −0.018% ~ +0.023% |

   即：本趟对**未规范化**文本的测量与上一轮**完全一致**；对**旧版规范化后**文本的复算与
   旧 `code` 列一致到 0.02% 以内 —— 这同时证明旧 `code` 列确实是旧版 normalize 建的。

### 3.5 ⚠️ 由此推翻 Table 16 的一条「待重测」判断

Table 16 原话：code_raw 上 `entropybpe-16000` 与 `bpe-4000` 的翻位「**很可能是规范化器的产物**」。

重测结果（同一文本、四种口径）：

| 口径 | `bpe-4000` | `entropybpe-16000` | 更粗的是 | 间距 |
|---|---:|---:|---|---:|
| `code_raw`（**不**规范化） | 1.3591 | 1.3477 | `bpe-4000` | 0.84% |
| `code` 语料（**修复后**，本趟建） | 1.3609 | 1.3490 | `bpe-4000` | 0.88% |
| `code` 语料（**修复前**会是什么样） | 1.4398 | 1.4592 | `entropybpe` | 1.33% |
| `code` 语料（旧产物，2026-10-04） | 1.4401 | 1.4589 | `entropybpe` | 1.29% |

**修好之后，`code` 列与「未规范化的原始代码块」站到了一边（都是 `bpe-4000` 更粗），
所以那一处翻位不是规范化器的产物 —— 它是代码域本身的性质。**
但它只有 **0.84–0.88%** 的间距，仍然在刀刃上，**不建议当结论**；
建议的表述是「`entropybpe-16000` 与 `bpe-4000` 在代码域上不可分」。

---

## 四、产物、命令与失败

### 4.1 产物（路径 / 生产者 / 白名单）

| 产物 | 生产者 | gitignore |
|---|---|---|
| `corpus/md-mix-slice`（v `361db26e9943`，16,379 篇 / 57.34M 字符 + `char-of-wiki330m` 分词产物） | `python -m data.mnbvc build` + `research/retokenize.py` | `corpus/` 本就忽略 |
| `corpus/notes-code`（v `fa5bf3d31ac4`，691 篇 / 201,651 字符，8 个分词产物） | `python -m data.pipeline sample --local-dir` + `retokenize` | 同上 |
| `research/results/fertility-k12.json` | `measure_fertility.py`（仓库外，与 fertility-crossdomain.json 同一份） | 已加 |
| `research/results/k12-mixed-domain.json` | `research/k12_mixed_domain.py`（新） | 已加 |
| `research/results/scale-budget.json` | `research/scale_budget.py`（新） | 已加 |
| Table 18 / Table 19 生成器 | `research/summary_tables.py` 新增 `table_k12_fertility()` / `table_k12_math_symbols()`，并注册进 `main()` | — |
| 新增守卫 | `tests/test_k12_mixed_domain.py`（3 条，本地直调全过） | — |

**没有 commit、没有 push**；`paper/tables.md` **没有重新生成**（另一路 agent 正在改
`summary_tables.py`，重生成会把它的 Table 17 半成品一起写进已提交文件）。

### 4.2 确切命令

```powershell
# 0) 环境
df -h 等价物：Get-PSDrive -PSProvider FileSystem      # C 42.8 / D 131.0 / E 342.6 GiB 可用

# 1) MNBVC：探镜像 → 选切片 → 下载 → 逐域量 → 建语料 → 分词
python _dsh_gpu/mnbvc_task/probe_mirror.py liwu/MNBVC _dsh_gpu/mnbvc_task/mirror-tree.json
python _dsh_gpu/mnbvc_task/list_files.py
python _dsh_gpu/mnbvc_task/fetch_slices.py --domains book,code,co_ann_report,gov,law,math,news,academic_paper,wiki
python _dsh_gpu/mnbvc_task/survey.py
python _dsh_gpu/mnbvc_task/law_math_gap.py
python -m data.mnbvc build --src D:/my_projects/_dsh_gpu/mnbvc_task/corpus-md --out corpus/md-mix-slice `
    --target-tokens 4e8 --per-domain-chars 8e6 --domains book,code,co_ann_report,gov,news,academic_paper,wiki
python -m research.retokenize --corpus corpus/md-mix-slice `
    --tokenizer-dir corpus/wiki-330m/tokenized-3b93269852cf/char-pad32000/tokenizer `
    --name char-of-wiki330m --force

# 2) K-12 × 三个域
python -m data.pipeline sample --local-dir D:/my_projects/_dsh_gpu/notes-code --out corpus/notes-code `
    --tier panel --target-tokens 1e9 --min-chars 1 --val-frac 0.005 --seed 42 --shard-chars 2e8
python _dsh_gpu/mnbvc_task/retok_all.py     # code 全 8 个分词器；k12 只补 subchar
python _dsh_gpu/measure_fertility.py --repo . --wiki-corpus corpus/wiki-330m `
    --wiki-tokenized corpus/wiki-330m/tokenized-3b93269852cf `
    --corpus code=corpus/notes-code --corpus k12=corpus/k12-mix `
    --raw-dir "code_raw=D:/my_projects/_dsh_gpu/notes-code" `
    --wiki-direct-sample-chars 2000000 --no-docwise `
    --out research/results/fertility-k12.json
python _dsh_gpu/render_fertility.py research/results/fertility-k12.json
python -m research.k12_mixed_domain --out research/results/k12-mixed-domain.json `
    --extra-source "code_raw=D:/my_projects/_dsh_gpu/notes-code"
python _dsh_gpu/mnbvc_task/analyze_fertility.py

# 3) 预算
python -m research.scale_budget --out research/results/scale-budget.json

# 4) 唯一一次 pytest（basetemp 在仓库外）
python -m pytest tests/test_comment_policy.py tests/test_gitignore_tracks_results.py `
    tests/test_summary_tables.py tests/test_mnbvc.py tests/test_retokenize.py `
    tests/test_local_dir_corpus.py tests/test_budget.py -q `
    --basetemp "D:/my_projects/_dsh_gpu/pytest_basetemp"
```

### 4.3 失败与限定（不粉饰）

1. **pytest：4 failed / 49 passed（49.23 s）。四条失败没有一条来自本趟的改动。**
   - `test_every_result_artifact_is_allowlisted`：磁盘上有 **9 个结果产物没有白名单**
     —— `bench-contamination.json`、`pilot-l-generation.{json,jsonl,md}`、
     `pilot-l-gen-prompts.json`、`scorecard.{json,md}`、`std-bench-cpu-{ceval,cmmlu}.json`。
     全是**另一路 agent 正在做的**（对应未跟踪的 `research/bench_contamination.py`、
     `research/scorecard.py`、`research/std_bench_cpu.py`、`research/generation_panel.py`）。
     本趟的三个产物全部在白名单里。
   - `test_no_file_exceeds_its_baseline` / `test_baseline_is_not_stale`：棘轮被
     **`research/generation_panel.py`（2 条违规，基线 0）**顶破，总数 136 → 138。
     本趟新增的两个模块 `research/k12_mixed_domain.py`、`research/scale_budget.py`、
     以及新增测试 `tests/test_k12_mixed_domain.py` 的违规数都是 **0**。
   - `test_allowlist_has_no_stale_entries_for_deleted_files`：当时 `fertility-k12.json`
     已加白名单但产物还没写完（跑了两小时的 fertility 还在跑）。**现已自愈。**
2. **`measure_fertility.py` 这一趟带了 `--no-docwise`**（口径偏差，必须写明）：上一轮该脚本
   默认还算「逐文档跳过 OOV」那一列，本趟关掉了 —— 因为那一列**只是为 `subchar` 存在的**，
   而 `subchar` 在本趟的三列里有两列直接抛 `KeyError`，唯一能用它的列（wiki）本来就有值；
   关掉它把运行时间减半。**主口径（逐分片直接重编码的 B/token）与上一轮逐字相同。**
3. **`fertility-k12.json` 里 wiki 的 `chars_per_token` 被磁盘 CRLF 污染了，不要引用。**
   `measure_fertility.py` 用「磁盘字节 − manifest 字节」推文档分隔符数，而 Windows 上
   `raw/*.txt` 是 CRLF（`Path.write_text` 的换行转换），差额里混进了 10,730,158 个换行字节。
   **B/token 用的是 manifest 自洽的两个数，完全不受影响** ✅；wiki 的 B/字符 直接读
   `char` 的 B/token = **2.5438**。
4. **`law` / `math` 没进语料**（§1.2）。我没有改 `data/mnbvc.py`（仓库源码，留给统一提交），
   也没有用仓库外 adapter 硬凑一份语料 —— 那会让产物的生产者不在仓库里。
5. **「争抢下 ~5.4 h」这条记录我在仓库里没找到**（§2.2 末）。它只作为上界场景入表。
6. **`subchar` 的 K-12 列是空的**（整片 `KeyError`），所以「subchar 在混排域的 B/token」
   这个数**不存在**，报告里用词表外字符数（2,881 种 / 0.818%）与逐符号覆盖率代替。
   `--no-docwise` 也意味着没有「跳过 OOV 文档后的代理值」。
7. **K-12 语料含 0.413% 的 PUA 私有区字符**（§3.2），这是既有语料的质量问题，
   不是本趟引入的；但它直接影响 `char`/`subchar` 的 OOV 统计，所以两条都报了。
8. **没有实测、也不打算实测任何 250M/500M/1B 的训练**（任务要求）。
   上表里 250M/500M/1B 的**卡时来自实测吞吐 × 解析式 FLOPs**，其中「大模型的 FLOPs/s
   与 L 档相同」是一个**未验证的假设** —— 这是全表唯一的非实测环节，已用两个场景标出敏感度。
9. **`render_fertility.py` 的输出里没有 `k12` 列。** 那个脚本把管线列写死成
   `PIPELINE_COLS = ("wiki", "notes", "code")`，所以它只印 wiki/code/code_raw。
   我**故意没有改它**（保持与上一轮逐字节相同，sha256 `498cc2e1149b13b1`，这样
   「旧 `code` 列能被逐位复现」才成立）；`k12` 的名次比较由 `analyze_fertility.py`
   与 `summary_tables.table_k12_fertility()` 给出。两处结论一致。

### 4.4 留给「统一提交那一次」的清单（本趟**只写、未提交**）

本趟涉及的文件（其余未跟踪文件都属于另一路 agent）：

```
M  .gitignore                     +17  行：三条结果白名单（含生产者说明）
M  research/summary_tables.py     +195 行：table_k12_fertility / table_k12_math_symbols
                                        + 两个模块常量 + _k12_* 三个辅助 + main() 注册
                                        （该文件 sha256 本趟结束时 = 02c27eebb116bcf9；
                                         它的 2 条注释违规是**改动前就有的**，本趟没增没减）
?? research/k12_mixed_domain.py   新生产者（注释违规 0）
?? research/scale_budget.py       新生产者（注释违规 0）
?? tests/test_k12_mixed_domain.py 新守卫 3 条（注释违规 0，本地直调全过）
?? research/results/fertility-k12.json     18,156 B
?? research/results/k12-mixed-domain.json  75,325 B
?? research/results/scale-budget.json      31,405 B
（corpus/md-mix-slice、corpus/notes-code 在 corpus/ 下，本就忽略）
```

⚠️ `research/summary_tables.py` 在本次会话期间**被两个进程同时改过**（另一路在加
Table 17 生成器 `table_l_generation`）。我是在它的 +153 行状态下插入的，结束时它显示
+351 行且两个函数都注册成功、两张表都能渲染 —— 但**提交前请再核一次**
`table_k12_fertility` / `table_k12_math_symbols` 还在不在 `main()` 的 `parts` 里。
