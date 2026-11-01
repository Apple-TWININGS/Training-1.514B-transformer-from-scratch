# 从零训练一个 Transformer

不用任何建模框架：分词器、注意力、优化器、数据管线全部手写，从 1,295,872 参数的玩具一路做到 **1B** 参数。
**当前状态（2026-11-01）**：
**500M 线上当前最好的臂是 `arm11`** —— 新卷 `bench300-v3`（299 题、零泄漏）**19.7% 逐题 / 17.2% 维度等权**
（贪心口径；旧版本文档里的「最佳」是 `arm6` 17.7% 与 `S11` 期末 34.5%，都是旧口径，见第五节与 `docs/eval/臂对照-20261031.md`）；
语料 `corpus-v20` = **33,026,524,661 token** 已定稿、账实逐分片一致，
**v21 = 30.02B 配额 + 逐篇掩码**（不物理拷贝）：**质量掩码 35/35 完成**、**近重去重已做并重新配平**（`docs/v21-配额与掩码-30B.md`）；
主实验 **1B 仍未开跑**，形状已定 **1.171B（d2048 / 23 层 / 16 头 / kv2 / 65k）**，002 实测 **20,319 tok/s 单卡 · 30,361 tok/s 双卡 ⇒ 30B ≈ 11.4 天**；
**SFT 数据完成重建**：`docs/sft/buckets_final4/`（24 个桶，`sft_code` 2,000 条 100% 可编译，见第六节）。

> 本文所有数字都带出处：`docs/…` 是结论页，`docs/evidence-*/…` 是原始 JSON，`ops/…` 是能重跑的脚本。
> 没有出处、或两次口径对不上的数字，一律不写。

## 一、主实验：1B 架构与训练配置

主实验是 **1B dense**，不是 500M。500M/336M/250M 那条线已经收官，结论压缩在第五节。

| 项 | 值 |
|---|---|
| 参数量 | **1.171B**（23 层；`GPT500` 实例化后 `numel()` 计数） |
| 形状 | `GPT500(vocab=65536, d=2048, n_layer=23, n_head=16, n_kv=2, modern, tie)` |
| FFN / 归一化 / 位置 | SwiGLU；RMSNorm + QK-Norm；RoPE；绑定词嵌入 |
| 优化器 | Muon（矩阵参数）+ AdamW（嵌入与标量） |
| 训练预算 | **30B token**（v21 配额） |
| 实测吞吐（002 · A800 80G） | 单卡 bs2 **13,474** → bs6 **20,319 tok/s**；双卡 DDP **30,361 tok/s**（**效率 75%**） |
| 工期 | **30B ≈ 11.4 天**（双卡实测口径；20.6B ≈ 7.9 天） |
| 不采用 | `torch.compile` 只 **+4%**；`flash-attn` **不需要**（`F.scaled_dot_product_attention` 已走 FlashAttention-2 kernel） |
| 分期 | base **75%** / mid **18%** / decay **7%**；LR 1.0× / 0.2× / 线性→0；mid 期 **数学×2 / 代码×1.5 / 书籍×3** |

出处：形状与参数量见 `docs/gpu-training/1B-预训练.md` §零.1；吞吐与工期是 002 上真跑的
`ops/eval/_bench_1b_sweep.py`（bs×compile 扫描）与 `ops/eval/_bench_1b_ddp.py`
（`torchrun --nproc_per_node=2`，末行直接打印 30B 天数）；flash-attn 结论见 `_bench_1b_sweep.py` 文件头；
分期配比见 `docs/分期训练与算力取舍.md` §三 与 `paper/paper.tex` 的 `tab:stages`，实现是
`ops/train/_stage_schedule.py` + `ops/train/_train_1b_stream.py`。

> ⚠️ **一处已知不一致**：根目录 `config-1b.yaml` 与 `ops/train/_train_1b_stream.py:42` 的 `ARCH` 仍是旧口径
> **1,031,906,816（d1536 / 32 层 / 12 头）**，`tests/test_config_1b.py` 的期望值也锁在旧值上。
> 文档这里的 1.171B 是 002 实测配置；**配置与测试需要同步改**，本次只对齐文档、未动代码与配置。
>
> 旧口径「35,100 tok/s / 6.8 天 / 20.6B」已作废 —— 那是 1.03B 形状的估算，未在 002 上复现。

两条实现细节值得单独写下来（都不是风格问题，是数量级问题）：

- **加权按 token 计，不按分片个数**。skypile 一片 900 MB、book 一片 20 MB，按分片加权会把书籍份额夸大 **45 倍**，
  而那恰好是分期配方声称要改的那根轴（`docs/分期训练与算力取舍.md` §三）。
- **分片顺序用指数竞争法**（O(n log n) 一次排序），不是每步做一次 O(n) 轮盘抽样（同上）。

**这套分期配方目前是「零额外算力」，不是「已验证有效」**：三臂对照（250M/336M、1B token/臂、判 BPB、
门槛 >2%）还没跑，所以本文不给效应量。省钱的验证方案写在 `docs/分期训练与算力取舍.md` §四。

## 二、语料 v20 现状

```
33,026,524,661 token · 78 profile · 128 分片
记账 == 磁盘实际（逐分片差异 +0）· 软链 0
跨 profile 篇级精确去重 70,500,225 篇 = 0 篇重复
v20 = corpus-v19 全量硬链 + 代码新料（逐分片账目核对）
```

| 类别 | 占比 | token（同一份账目） | 说明 |
|---|---:|---:|---|
| 中文网页 / 其他 | 53.2% | 17.59B | skypile（双机切片）、news、zh_extra 等 |
| 代码 | 34.9% | 11.51B | starcoderdata 新料 10.04B + code_plus / cpp_plus_dd 旧料 |
| 数学 | 6.5% | 2.15B | math_arxiv / math_numina / math_web |
| 英文 | 2.1% | 0.68B | en_dedup |
| 小说 | 1.2% | 0.40B | |
| 百科 | 1.2% | 0.40B | |
| 对话 | 0.7% | 0.22B | |
| **书籍** | **0.2%** | **0.08B** | **最大短板**，靠 OCR 补（第四节） |

占比与规模见 `docs/corpus-v20-审计结论.md` §一；token 列见 `docs/evidence-20261028/audit_v20.json`
与 `paper/paper.tex` 的 `tab:v20`（同一份账目）。

### 去重：整篇级是干净的

- **跨 profile 篇级精确去重（blake2b-64）**：**70,500,225 篇 → 0 篇重复**
  （`docs/evidence-20261028/xdrop_v20.json`，脚本 `ops/dedup/_hash_one.py` + `_xdedup_merge2.py`）。
  `skypile_worker`（5.57B）与 `skypile_019`（5.55B）是同一批语料在两台机器上分别切片，分片区间不重叠，
  因此也没有整篇重复。
- **代码语料**：R1+R3+R4 把 **10,510,608,196 → 10,043,724,557 token（95.52%）**；再上 R2 MinHash
  只多抓 **313 篇（0.009%）**——上游 `starcoderdata` 已经去过重。账目在
  `ops/serve/_worker_chat.py` 的 `STATS["dedup"]`，两列比值可复算。
- **8-gram 复读率**（每分片 6 个 2000-token 窗口，全语料 1,536,000 token 口径）：

| 语料 | 8-gram 唯一率 | 复读率 |
|---|---:|---:|
| 旧 `corpus-65k`（小模型臂实际训练用的） | 0.7849 | **21.5%** |
| 旧 `corpus-clean` | 0.9194 | 8.1% |
| 旧 `skypile_worker` | 0.9719 | 2.8% |
| **v20 全部** | 0.9076 | **9.2%** |
| v20 去掉代码类 | 0.9471 | 5.3% |
| v20 去掉代码 + `add_1027` | 0.9720 | **2.8%** |
| v20 只算代码类 | 0.8208 | 17.9% |

- **剩下的重复是「语法标记」，不是内容**：对 `add_1027`（1.33B token）抽 259 篇 / 45,042 句做句子级诊断，
  篇内重复 2.4%、跨篇共享句 2.7%，最高频的「共享句」是 `\end{equation}`（476 次）、
  `\begin{equation}`（297 次）、`\begin{eqnarray}`（154 次）。所以：**不对它做第六轮去重，也不删代码里的标记语法**。
- **「复读机」观感的归因链条**：旧预训练语料 21.5% 复读 + **SFT 语料 52.4%** 复读
  （214 个文件 / 13,624,005 字，段落级精确重复占 24.9%），不是模型容量或训练配方问题。
  这个 52.4% 是 **2026-10-31 分桶之前**那批 `master_sft.jsonl` 的口径；重构后的 18 桶数据见第六节。
  短生成实测（20 次，5 条件 × 4 变体，13-gram 检索）里**没有复述**：13-gram 命中 0–0.7%，
  输出内复读率 0–2.3%，与中性基线无差异（`docs/叙事能力与复读-实验结论.md` §二、§三）。

以上全部出自 `docs/corpus-v20-审计结论.md`（§一至§四）与 `docs/叙事能力与复读-实验结论.md`。

## 三、关键实测

| 实测项 | 结果 | 口径 |
|---|---|---|
| **单卡吞吐（1.171B）** | **13,474（bs2）→ 20,319（bs6）token/s** | 002 A800 80G，`ops/eval/_bench_1b_sweep.py`，micro=1 卡 |
| **双卡 DDP（1.171B）** | **30,361 token/s · 效率 75% ⇒ 30B ≈ 11.4 天** | `torchrun --nproc_per_node=2 ops/eval/_bench_1b_ddp.py --bs 6` |
| `torch.compile` | 只 **+4% → 不采用** | 同上（1.171B@bs6） |
| `flash-attn` | **不需要装**，SDPA 已派发 FlashAttention-2 kernel | `_bench_1b_sweep.py` 文件头 |
| 双卡稳态吞吐（旧口径） | 35,100 token/s，峰值 66 GB/卡 | **1.03B 形状**（d1536/32 层），已作废，勿引用 |
| 梯度检查点 | **−9%，负收益 → 不用** | 旧 1.03B 口径（显存省下来换不到更大的 batch） |
| accum 1 → 2 | **+17%** | 旧 1.03B 口径（这一步不是算力瓶颈，是调度） |
| KV cache | 逐 token 输出相同；**1103 → 364 ms/token = 3.04×** | CPU，32 token/次，贪心 64 token |
| Muon 占单步 | **19%** | 旧 1.03B 口径（5 种 2D 形状，3375 次小 kernel launch） |
| 批量 Muon | **仅 1.16×** | 同形状堆成 `torch.bmm`，launch 降到约 75 次 |
| Newton-Schulz 减步 | 更新方向偏差**可达 20%** | 5 步为基准，4/3/2 步逐档放大 |

- 1.171B 的吞吐：`ops/eval/_bench_1b_sweep.py`（bs × compile 扫描）与 `ops/eval/_bench_1b_ddp.py`
  （`torchrun --nproc_per_node=2`，末行直接打印「30B ≈ x 天」）；数字与 `docs/gpu-training/1B-预训练.md` §零 一致。
- 旧口径的消融（35,100 / −9% / +17% / 19%）：`docs/分期训练与算力取舍.md` §一 与 `ops/eval/_bench_1b_v3.py`，
  **都是 1.03B 形状（d1536/32 层）的读数，换到 1.171B 后未复测**。
- KV cache：`ops/eval/_kvcache_verify.py` 跑完直接打印两条时间与逐 token 一致性；这条是长生成实验的前置条件。
- **Muon 的三条是负结果，值得单独说**：Muon 一趟更新只占单步 19%，把它按形状批量化理论上该是大头，
  实测只拿到 **1.16×**——瓶颈不在 launch 次数，而在 bf16 Newton-Schulz 本身的矩阵乘法量；
  顺手想省的「5 步降到 3 步」也不便宜，因为 **NS 步数一减，更新方向就变了（偏差 20% 量级）**，
  那等于换了一个优化器而不是省了一点时间。脚本：`ops/train/_bench_muon_batched.py`、
  `ops/train/_bench_muon_steps.py`，原始读数已入库
  `docs/evidence-20261029/muon_bench.json`（319.1 → 275.9 ms、1.16×、chunk 4/8/16/32）
  与 `docs/evidence-20261029/muon_ns_steps.json`（5/4/3/2 步的耗时与偏差 0 / 33.5 / 20.4 / 68.9%）。
  单步五段占比见 `docs/evidence-20261029/profile_step.json`（dataload 0.0% / fwd+bwd 81.0% /
  opt.step 19.0%，单卡 18,845 token/s）。

## 四、v21 计划：进什么、什么状态

v20 的体量（33.03B）对 **30B 配额**的一轮是 **1.10 epoch**——总量不缺，缺的是**配比**
（`docs/post-training-data-plan.md` §三）。v21 要补的四块：

| 内容 | 规模 / 来源 | 状态 |
|---|---|---|
| 数学补量（`math_web` / AutoMathText 一族） | 质量分实测 P50=0.43，取 0.35 阈值 → 保留含 LaTeX 的 16% | **v21 只取 2.60B**（「10B 全量并入」那条已废） |
| 书籍 OCR | v20 里书籍只占 0.2%，是唯一「补不出来就永远缺」的知识块 | **第一批已 OCR 并入库**：`E:\_transfer\pack6\corpus_train` 178 本 → 清洗后 **112 本通过 / 24.9M token**，并入 `books_zh`（流水线 `051:/root/_ocr_pipeline.sh`） |
| 学堂在线 docs | 60 md / 2.6 MB，退火 + 抽知识点做 QA | **待定**（配额未写死） |
| 中文维基 历史/地理/考古 | 已筛 **147,065 篇 → 165,932,472 token**；文博类另 **20,581 篇 → 18,614,238 token** | **已入库（002）** |

> **2026-10-30 定稿：v21 = 30.02B 配额 + 掩码，不建 `corpus-v21` 目录**（`docs/v21-配额与掩码-30B.md`）。
> 12 类 30.02B（**这是按 v20 原始量分配的历史版本，已被去重后的实际配比取代**）：
> 中文网页 12.80B / 代码 9.90B / 数学 2.60B / 英文其它 0.74B / 中文专业 0.69B /
> 中文资讯 0.48B / 小说 0.40B / 百科 0.394B / 对话 0.214B / 中文书籍 0.096B / **英文书籍 1.58B** /
> 逻辑哲学 0.076B / 化学物理教材 0.045B。训练端按 quota 从 002 流式拉分片、按 `keep.npy` 跳过被淘汰的篇。
>
> **2026-11-01 现状（这一节是新的权威口径）**：
> ① **质量掩码 35/35 个 profile 全部完成**（002 `/root/v21/masks/`），旧版「已 31/35，剩 4 个」已过期；
> ② **近重去重已做，删得很凶**：`md_code` −66.0% · `jihu_java` −98.2% · `cpp_plus_dd` −83.8% · `md_law` −83.6%
> —— 因此**配额已按「质量 × 去重」后的可用量重新配平**（脚本 `ops/train/_quota_30b_plan.py`，输出
> 002 `/root/v21/v21_quota_30B.json`）；
> ③ 去重后 5 大类实际占比：**中文网页 39.0% · 代码 35.5% · 数学 9.6% · 英文 7.8% · 其它 8.1%**
> （其它含印尼语 1.0% / 书籍 0.4% / 化学 0.2%；这套 5 类与上面 12 类**不是同一套分组，不能相加**）；
> ④ 新增语料：印尼语 **309M**（fineweb-2 `ind_Latn`）· Gutenberg 英书 **1.61B**（13,551 本）+ 哲学 **108M**（855 本）
> · LibreTexts 化学/物理 **48M** · OCR 中文书 **24.9M**（112/178 本）。
>
> **2026-10-31 上传 / 字节核对**：`guten_books` **1,612,750,201 token**（13,551 本 / 4 片）、
> `guten_phil` **107,704,103 token**（855 本）已到 002 且逐字节核对（出处 `docs/进度-20261030-午休.md` §二/§三）；
> `stem_text`（LibreTexts 化学 + 物理教材）实测 **48,002,940 token**，与计划值 ≈45M 差 3M，
> 这个 profile 的 manifest 没有随仓库落盘 → **精确数字待核**。

书籍台账（2026-10-29 实测，取代此前互相矛盾的两组数字）：全书 **1,791 本**，其中
**1,038 本**缺文字层需 OCR、**753 本**有文字层走文本抽取。E 盘按「同名 + 同页数 + 体积差
≤2%」删掉 **50 本**真拷贝（剩 1,741 本）；worker 的 OCR 目录再清掉 **711 本**
（640 本有文字层、65 本已 OCR、2 本已被视觉转写），只留仍需扫描的 **1,080 本**，
A 档 40 本核心书**一本未动**。判据与复算脚本：`ops/corpus/_dedup_pdfs2.py`、
`ops/corpus/_prune_worker_books.py`、`ops/corpus/_check_a_tier.py`。

> 去重口径的教训：**不能按主题聚类**。按主题聚会把 `数学丛书[82 册]` 里 82 本完全不同的
> 专著（控制论·信息论 / 复变函数逼近论 / 代数几何(Hartshorne) …）判成 82 份拷贝，
> 建议删 81 本。文件名与 PDF 元数据同样不可靠——扫描版全是 `ssreaderprint` /
> `administrator`，按元数据归组会并掉 102 本不同的书。只有「同名 + 同页 + 同体积」
> 或内容级指纹才能作为判据。

1.6B 退火配额的分配也已算过（`docs/evidence-20261029/corpus_sources.md` §7）：
殆知阁史/集/子藏 **0.70B** · 维基历史地理 **0.35B** · 维基其他条目 **0.30B** ·
v20 现有高质片段回流 **0.18B** · 维基文博 **0.05B** · ctext **0.02B** = **1.60B**。
标题清单本身在 `docs/evidence-20261029/`（`zhwiki_histgeo_titles.txt` 305,626 行、
宽口径 354,978 行、文博 41,491 行），拉取规格见 `docs/evidence-20261029/zhwiki_pull_spec.md`。

有两条风险已经记在案，不是待发现的问题：中文维基 **36.4% 的条目 <200 字**（直接均权会拉低长文能力），
以及古文占 45% 偏高会让 1B 输出文言腔——两处的缓解办法同见 `corpus_sources.md` §8。

## 五、小规模实验线（250M / 336M / 500M）：只有结论

这条线已经收官，只留结论与入口，过程不在这里展开。

| 结论 | 一句话证据 | 入口 |
|---|---|---|
| **分词粒度不能用 loss 选** | BPB 排序与组合能力排序不一致，且符号随记账口径翻转；L 档 15 对分词器在 t≥3 下**一对都分不开** | `paper/paper.tex` §`sec:trackA`、`paper/tables.md` |
| **现代栈值 0.2 nat 左右** | `A1`（modern+Muon，500,761,600）比 `A2`（legacy+AdamW，509,678,080）好 **0.246 / 0.193 / 0.204 nat**（0.5/1.0/1.5B token），zh/en/code 三路全赢；**这是中点读数，不是终点** | `docs/reports/训练报告.md` §3.3 |
| **补课能拉起 336M，但有顶** | `L6` 期中 219 题 **31.9%** / 期末 118 题 **23.2%**，同口径 `xlv16` 只有 15.8% / 7.1%；再加同类数据回到平台（未见过 201 题停在 63–64） | `docs/bench/补课四轮总账.md` |
| **安全分和闲聊是同一张嘴上的零和** | `L6` 期末 `safety` **13/24**，代价是寒暄张口「打 120」；`L8` 把安全压到 4.5% 后 **0/24**，寒暄不再带号码 | 同上 §六 |
| **500M 的 SFT 臂打得过 0.8B 基座** | `M500L_S11` 期末 118 题维度等权 **34.5%**，外部 0.8B 基座 29.8%（期中 26.2% vs 52.9%）。⚠️ **历史口径**：旧判据、且 S11 在新卷上只有 **10.7%** | `docs/bench/排行榜.md`、`paper/paper.tex` `tab:current` |
| **累积臂的当前最好 = `arm11`** | 新卷 299 题 **19.7% 逐题 / 17.2% 维度等权**（贪心），safety **17/49** 全线最高；`arm10b` 19.1%、`arm6` 17.7%、期末卷 `S11` 34.5% 均低于或不可比 | `docs/eval/臂对照-20261031.md` §零/§一 |
| **端侧能跑** | 336M 四臂 **6.9–8.0 tok/s**、增量内存约 2.45 GB；0.8B instruct 只有 **0.48 tok/s** | `docs/bench/效率-本机.md` |

> **口径提醒**：这一节前三行都是**旧卷/旧判据**下的数；`arm11` 的 19.7% 是**新卷 299（零泄漏）**。
> 两套数字不可比，**不要把它们放进同一张排行榜**（原因见 `docs/eval/臂对照-20261031.md` §零）。

硬件基础是同一套：`ops/` 下的起臂、预检、巡检、去重闸、语料建库脚本对所有规模和所有阶段共用。

## 六、SFT 数据现状（2026-10-31 分桶重构）

上一版把 4 种格式混在 `master_sft.jsonl` 一个文件里 —— 代码占 **41.6%**、人设只有 **0.3%**，
训出来的既不是人设模型也不是代码模型（诊断见 `docs/sft/buckets/_buckets.md`）。
2026-10-31 拆成 **18 个桶**，走「原始 → 去重 → 修硬问题」三段，训练端按桶取、按占比**重复采样**
（不是丢数据）：

| 阶段 | 目录 | 桶 | 条数 | 报告 |
|---|---|---:|---:|---|
| 原始 | `docs/sft/buckets/` | 18 | **77,750**（9,900,323 字 ≈ 6.19M token） | `_buckets_total.md` |
| 去重 | `docs/sft/buckets_dedup/` | 18 | **77,288**（删 462 = 0.59%） | `_dedupe_report.md` |
| 修硬问题 | `docs/sft/buckets_fixed/` | 18 | **77,106**（−182） | `_fix_report.md` |
| **重建（现行）** | **`docs/sft/buckets_final4/`** | **24** | 见下表（`arm10b`/`arm11` 就是用这一版训的） | `_repair_audit.md`、`_audit_knowledge.md`、`_audit_gen_code.md` |

### 2026-10-31 晚：7 个桶重建（`buckets_final4/`，现行）

这一步不是"再去一次重"，是**发现有的桶本身是坏的**，重造了。全部做过程序化复核，
行数 2026-11-01 直接数 `buckets_final4/*.jsonl` 复算过：

| 桶 | 修前 | 修后 |
|---|---|---|
| `sft_code` | 4,309 条（**64% 编译失败**） | **2,000 条 100% 可编译** |
| `sft_code_zh` | 684 条（含截断） | **664 条**（全可编译） |
| `sft_creative` | **只剩 1 条**（拼诗根源） | **154 条** |
| `sft_reason_cot` | 62 条序列题答案错 | **2,446 条**（含常识 178） |
| `sft_arith_vert` | 无 | **897 条**（逐条重算 0 错） |
| `sft_commonsense_neg` | 无 | **128 条**（复核 0 错） |
| 知识桶事实 | 核对出 **11 处**错（海淀面积、日晷、进京证、地铁换乘、弹簧、PTC 电阻…） | 已全部修正 |


去重键是**记录级** `blake2b(norm(prompt) + "\x00" + norm(answer))`。若按 prompt-only 会删掉 **1,806** 条
（记录级只删 430 条，等于**多删 1,376**；`sft_tool` 557→1、`sft_creative` 338→1、`sft_notes` 1,608→1,243、
`sft_kb_facts` 45,240→45,097）—— 被多删掉的是「同题不同答」的真实样本，不是重复（`_dedupe_report.md` §1）。

三个硬问题的修法（`_fix_report.md`）：① 答案含 U+FFFD / C0 控制字符**整条丢**
（notes 177 / debug 3 / baike 3 / code 1）；② 超长答案退到最后一个句末标点再截
（code 1,073 / notes 96 / cont 24）；③ `sft_kb_facts` 每行打 `structural: table_qa`，
内容不动但**不进对话桶混训**（表格型 QA，24% 答案 <5 字）。

### 18 个桶与建议占比

条数与两个占比都抄自 `docs/sft/buckets/_buckets_total.md`（同一份单桶总账，按 token 降序）：

| 桶 | 条数 | 现状占比 | 建议训练占比 | 用途 |
|---|---:|---:|---:|---|
| `sft_code` | 4,428 | 39.1% | 20% | LeetCode，只给实现 |
| `sft_kb_baike` | 15,000 | 17.2% | 12% | 百科知识 |
| `sft_debug` | 1,498 | 10.1% | 8% | 三段式排障（【问题】【报错】【回答】） |
| `sft_notes` | 1,608 | 8.3% | 20–25%（`_buckets.md`） | 学堂笔记问答 |
| `sft_kb_facts` | 45,240 | 6.2% | 10% | 表格型事实 QA（打 `table_qa`） |
| `sft_notes_html` | 1,146 | 5.8% | 18% | 本地 HTML/MD 笔记 → 问答 |
| `sft_kb_med` | 1,500 | 4.9% | 2% | 医学 |
| `sft_notes_bili` | 391 | 2.1% | 2% | 视频稿笔记 |
| `cont_persona` | 645 | 1.7% | —（**不进 SFT**） | 续写类，只给 mid/decay 当长文 |
| `sft_life_kb_gen` | 1,453 | 1.4% | 6% | 北京小吃 223 / 交通 194 / 清华 146 / 胡同 125 / 地理 141 / 城市 36 |
| `sft_kb_psy` | 1,500 | 1.2% | 2% | 心理 |
| `sft_persona` | 1,573 | 0.8% | 8% | 陈深口吻（小模型人格锚点） |
| `sft_safety` | 334 | 0.4% | **待核** | 安全对齐（`_safety.md`） |
| `sft_tool` | 557 | 0.3% | 6% | 严格一行 JSON |
| `sft_life_kb` | 289 | 0.2% | —（不进 SFT 主线） | 生活/地域知识 |
| `sft_creative` | 338 | 0.2% | 4% | 情绪回应 |
| `sft_recipe` | 202 | 0.1% | 1% | 菜谱 |
| `sft_persona_home` | 48 | 0.0% | 1% | 世界观/家居 |

> **口径三注**：① `sft_notes` 在 `_bucket_report.py` 的 SUGGEST 表里没有条目（总账显示「—」），
> 20–25% 取自 `docs/sft/buckets/_buckets.md`；`sft_safety` 两处都没有建议值 → **待核**。
> ② 表里是**原始 `buckets/`** 口径；去重/修复后各桶条数以 `buckets_fixed/` 为准
> （`_fix_report.md`，如 `sft_life_kb` 289→76、`sft_tool` 557→453、`sft_notes` 1,608→1,425）。
> ③ `-182` 是 `buckets_dedup/` 与 `buckets_fixed/` 的逐文件行数差；`_fix_report.md` 的「丢弃(乱码)」列
> 加总是 184，差 2 来自该报告把 `sft_kb_baike` 原条数记成 15,002（`buckets_dedup/` 实际 15,000）—— **待核**。
> ④ **这张表已经不是现行口径的数据**：`sft_code` 4,428 是原始桶的数，重建后是 **2,000**；
> `sft_creative` 338 → **154**；另有 `sft_arith_vert` 897 / `sft_commonsense_neg` 128 / `sft_instr` 127 /
> `sft_agent_loop` 592 是这张表里没有的新桶。**以 `buckets_final4/` 与 `docs/eval/臂对照-20261031.md` §五 为准。**

### 051 上的 5 个臂（2026-10-31）

- **基座** `M500L.best`（500M），5 个**累积式**臂，每臂 **8,000 步**、只对答案算 loss（prompt 段遮 `-100`），
  训练器 `ops/train/_sft_from_ckpt_051.py`；臂定义在 `ops/train/_build_arms_500m.py`：
  A1 知识打底（notes_html + kb_baike + kb_facts + notes + bili）→ A2 + 语言灵魂（persona / persona_home / creative，各 ×3）
  → A3 + 代码排障（code + debug）→ A4 + 工具安全（tool / safety 各 ×4）→ A5 + 生活领域（life_kb_gen / recipe / med / psy）。
- **已完成（04:20）**：best 链 arm1 到 **step 4000/8000**，loss **5.3–6.2**；S16 权重已到盒子上。
  5 臂按「每臂约 20 分钟」排（`docs/夜间交接-20261031.md`）；8,000 步那次的启动命令行**不在仓库里**
  （`ops/train/_chain_arms_*.sh` 存的还是 800 步版）→ **待核**。
- **评测**：跑完的臂用现成题库 `docs/bench/bench200.json`（300 题）+ `ops/_bench_pt_run.py`
  （贪心 temp0、禁 3-gram、EOS 停、上限 256），汇总 `ops/_bench_report.py`，入口 `ops/eval/_bench_arms_051.sh`。
- **S16 续训线**：`M500L_S16` 基座 + `docs/sft/arms/arms_s16gap/`（已剔除 S16 训过的 1,512 题）：
  各臂 63,345 / 69,057→66,195 / 74,982→72,120 / 77,990→73,304 / 82,645→77,959（`docs/sft/_s16_overlap.md`）。
- ⚠️ **这一轮 5 臂是用 `buckets_dedup` 打包的**（`ops/train/_build_arms_500m.py` 第 23 行；臂文件 02:56 落盘），
  而三个硬问题的修复 03:38 才落进 `buckets_fixed/` —— **本轮（arm1–arm8）不含修复**。
  下一轮起臂要把 `BUCKETS` 改指 **`docs/sft/buckets_final4/`** 再打包。臂数据与 `_transfer/` 的 tgz 都不入库（`.gitignore`）。
- **后续（2026-10-31 傍晚起）**：`arm10b` / `arm11` 就是**用修好并重建后的 `buckets_final4` 训的**，
  新卷 19.1% / **19.7%**（详见 `docs/eval/臂对照-20261031.md` §一、§五）。也就是说
  「修数据」这一步是有效的（+2.0 点），但增益集中在 safety 与算术，不在知识面。

## 七、目录结构

```
train.py              玩具线训练入口（字符级 / BPE，读 config.yaml）；conftest.py + pytest.ini 测试装置
config.yaml           字符级玩具基线的超参（128 维 / 4 层）——**不是**主实验配置
config-1b.yaml        1B 主实验超参（⚠️ 仍是**旧口径** 1,031,906,816 / d1536 / 32 层；002 实测配置是 1.171B / d2048 / 23 层，见 `docs/gpu-training/1B-预训练.md` §零.1，配置与测试待同步）
data/                 语料构建与分词（切分、清洗、BPE 训练、manifest）
research/             预训练 / SFT / 评测 / 报告生成（60+ 个模块）
teaching/             教学与工具脚本（generate / rag / quantize / dashboard / mini_transformer /
                      build_corpus / complete_ai_toolkit 单文件旧版）
ops/                  运维脚本：dedup/ 五轮去重闸 · corpus/ v15–v20 建库与审计 · train/ 1B 流式训练与分期调度
                      · sft/ SFT 去重与 QA 生成 · eval/ 吞吐消融 / KV cache / 叙事探针 · serve/ 对话页
                      · scratch/ 一次性试验 · scripts/ 单次远端脚本
docs/                 文档；docs/reports/ 报告与素材（训练报告、研究报告、模型金句、training_data.txt）
                      · docs/sessions/ 交接与状态（HANDOVER、PROVENANCE、纪律、旧版全文 README）
                      · docs/evidence-20261028|29/ 原始证据 JSON 与标题清单
paper/                论文（paper.tex）与表格（tables.md）
tests/                3,232 项测试（`pytest tests --collect-only` 实测；口径守卫、不变量、报告一致性）
corpus/               语料产物（不入库，可由脚本重建）
```

全部文档的入口是 `docs/INDEX.md`（问题 → 结论 → 证据 → 复现命令）。

## 八、复现命令

```bash
# 语料：配比 / 8-gram 复读 / 质量 / 语言纯度（v20，抽样 1,536,000 token）
python ops/corpus/_audit_v20.py

# 旧语料同口径对照（21.5% 那一行）
python ops/dedup/_audit_old_corpus.py

# 篇级精确去重：70,500,225 篇 → 0 篇重复
python ops/dedup/_hash_one.py
python ops/dedup/_xdedup_merge2.py

# add_1027 的 LaTeX 标记诊断（\end{equation} 476 次）
python ops/dedup/_probe_add1027.py

# 1B 吞吐（1.171B）：单卡 bs×compile 扫描 + 双卡 DDP 实测（会直接打印 30B 天数）
python ops/eval/_bench_1b_sweep.py --bs-list 2,4,6 --steps 8
torchrun --nproc_per_node=2 ops/eval/_bench_1b_ddp.py --bs 6 --steps 10

# 1B 吞吐：旧 1.03B 口径的双卡消融（历史，勿与新数混比）
torchrun --nproc_per_node=2 ops/eval/_bench_1b_ddp.py
python ops/eval/_bench_1b_v3.py

# v21 配额：按「质量 × 去重」后的可用量重新配平（跑在 002 上）
python ops/train/_quota_30b_plan.py

# KV cache：逐 token 一致 + 加速比
python ops/eval/_kvcache_verify.py

# Muon：单步占比 / 批量加速比 / NS 步数敏感度（1B 配置，需 GPU）
python ops/train/_bench_muon_batched.py
python ops/train/_bench_muon_steps.py

# SFT 语料：唯一 pair（113,002）+ 8-gram 复读率
python ops/sft/_sft_dedup.py
python ops/eval/_sft_corpus_dup.py

# SFT 分桶（18 桶）：原始 → 总账 → 修三个硬问题（去重那一步的记录级键见 _dedupe_report.md）
python ops/sft/_split_sft_buckets.py
python ops/sft/_bucket_report.py
python ops/sft/_fix_sft_issues.py

# SFT 臂数据（A 线全量 / B 线剔除 S16 已训题；产物 docs/sft/arms/ 不入库）
python ops/train/_build_arms_500m.py
python ops/train/_s16_gap_arms.py

# 叙事：20 次短生成 + 13-gram 命中
python ops/eval/_narrative_boundary.py

# 分期调度（被 _train_1b_stream.py 调用）
python -c "from ops.train._stage_schedule import parse_plan; print(parse_plan('base=0.75,mid=0.18,decay=0.07'))"
```

> 这些脚本多数是在训练机上跑的，里面的路径（`/root/autodl-tmp/...`、`D:\...`）是当时的机器；
> 复现时先把路径改成自己的。判据与阈值都写在文件头部，改之前先读那段注释。

## 九、已知短板

| 短板 | 占 v20 | 说明 |
|---|---:|---|
| **书籍** | **0.2%** | 最大短板，只能靠 OCR 补；v20 里没有任何替代品 |
| **中文历史 / 地理** | **0.00%** | 完全空白；补法是中文维基历史地理条目 + 殆知阁/ctext 典籍（第四节） |
| 中文文学 / 人文 | 2.95% | 偏少 |
| 百科 / 知识 | 1.97% | 偏少 |
| **代码偏高** | **34.9%** | 高于我们自己定的 20% 目标，只能靠分期配方按阶段降权；这个量级是否伤叙事与知识，**没量过** |

另外三条不是「数据缺口」而是「结论缺口」，同样必须写清楚：

1. **分期配方未验证**：只做到「零额外算力」，三臂对照没跑，不给效应量（`docs/分期训练与算力取舍.md` §四）。
2. **KV cache 的 3.04× 是 CPU 单条结论**：不向批式 GPU 解码外推（`paper/paper.tex` Limitations）。
3. **1B 的 Muon 配方未扫**：lr / 动量 / NS 步数都还没做过单变量扫描，NS 减步已经被上面那条负结果挡住了一半。
4. **「后半程平台化 / 复读是配比问题」缺 1B 尺度的证据**：支持它的防复读探针 **v1 已判无效**（136M / 3000 步 / 贪心，
   训练不足），v2（59M / 12,000 步 / temp 0.8）**正在跑**。在 v2 出来之前，这两句话只能当 500M 上的观察。

体量口径：v20 = **33.03B**，对 **30.02B** 配额的一轮是 **1.10 epoch**（33.03/30.02），
即"总量够、缺口在配比"（`docs/v21-配额与掩码-30B.md` §四）。
⚠️ 旧版这里写的是「对 20.6B 的一轮 = 1.6 epoch」「v21 = 1.46 epoch」—— 那两笔账是按 20.6B 预算算的，
换成 30B 配额后已作废。近重去重删得很凶（`jihu_java` −98.2%、`md_code` −66.0%），
所以 30.02B 是**去重后可用的 30.02B**，不等于"v20 里能挑出 30B"。

## 十、许可与来源

代码 MIT。语料均为公开数据集，逐源许可见 `docs/reports/训练报告.md` §3.2 与 `docs/sessions/PROVENANCE.md`；
其中一份 Q&A 源（311M token）原始 license 字段为空，**仅用于研究，不用于任何商业分发**。
训练数据本身不入库。
