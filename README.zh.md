# Laniakea-1.5B：从零训练一个 1.5B Transformer（中文版）

> 英文为**主版本**：[`README.md`](README.md)。本页与英文版同步，只写当前状态、结论和可复现路径。

一个 1.51B 参数的 modern decoder（d=2304、28 层、16 头、4 个 KV 头、SwiGLU 5120、RoPE、
QK-norm、tied embedding、4096 上下文），在两台 A800 上从零训练，作为 OSS 风险/合规审计
聊天产品的模型层。当前最新干净 SFT 为 **V5 clean**（见下），不再用 295/305 作为当前指标。


## 当前状态 — 2026-12-17

- **基座**：002 训练停在 **233,070 / 233,078**（缺旧分片 `k12__zhwiki_clean__zhwiki_p0_0024.clean.bin`）；最新保存 **233,000 / 45.81B tokens**，已备份；未生成 233,078。无 NaN/gnorm/磁盘问题；最后 5k 步每桶仍有采样。002 现为无卡。
- **最新干净 SFT（V5 clean）**：`ckpt_sft_233000_v5_style80_deleak.pt`（md5 `f081c7a6…`）；数据 `mix_v7_deleak` 195,266 + `fact_fix_v2` 1,000 = 196,266；style80 权重；1,500 步 / lr 1e-6。**610 clean 规则 330 / 语义 361；新题集 21/80 helpful 1.75；open20 中位 61；open20-v2 6/22 helpful 1.50**。610 已去泄漏、可独立评测。
- **旧臂对照**：style80 610 343/fact 35.7%；V7@216.5k 343/310；v6 340/327；ctV3 338/316（工具 48/125）；SFT224.5k 339/303（长答 153.5 字）；v4 610 污染、新题 19/80；长答 v1/v2/v3（51.5/78/73）失败已删。
- **仍弱**：答案短（61 字）；新题 reasoning 0/10、code 1/10、tool 2/10、knowledge 2/10；长答未解决；fact227 clean 待补测。
- **榜单**：已把 V5 clean 加进 [610 榜单图](docs/bench/board_merged.png) / [board_merged.json](docs/bench/board_merged.json) / [board610_semantic.png](docs/bench/board610_semantic.png)；[最新干净榜摘要](docs/bench/board610_v5clean_20261217.md)；[模型卡](docs/MODEL_CARD.md)。
- **HF**：尚未发布；V5 clean 可作短中答/合规候选，发前需补 fact227、safety/红队、HF/GGUF 导出与模型卡。陈深人格臂已训 v6→v6e（故事/笑话/EQ/代码/人格），但身份/关系/边界仍不稳；v6e 为正常数据版（训练/评测均不含摸类题），未达上线。
- **运维/清理**：051 已清失败长答臂与旧基座/旧臂，剩 **95G**；中台仍加载 style80；V5 clean 冷备到 049 已完成（`cold20261212/sft_v5_clean_233000.pt`，md5 `f081c7a6…`）；**E 盘 `E:\\checkpoint\\oss-v5-clean\\` 已完成并校验**；002 无卡，049 冷备基座 231,750。
- **历史章节**（下方）为过程记录；凡写“运行中/ETA 233,078/旧最佳”均按归档理解。

## 训练质量保障（A–E 检查清单，2026-12-11 起执行）

> 背景：12/10 审计发现"清洗版"语料其实是 `LIMIT=200M/桶` 的头部截断样本（维基 0 进入、小桶 0.06 遍），
> 导致 loss 好看但事实错误率 44%。本轮 A 退火（83h，200,750→233,078）开跑前把下面 A–E 全部落实，
> 任何一项不过不启动。

### A. 数据契约（启动前，全部通过）
| 检查 | 结果 |
|---|---|
| manifest 指纹 | `sha256=429bb7493a87b6142f061a9c506365e5447487e66c90a0fbd25266a49bce2b85` |
| tokenizer 指纹 | `sha256=9315e7cdac848215ed3d2829d6cd2d1a8fa14e32bdff3266150be701d397d885` |
| 权重合计 | Σ sample_weight = **6,356,495,232**（精确） |
| 桶数 | 35 profiles（13 非零 + 21 个 QA/工具桶权重 0 + 1 个多语言桶） |
| 维基回补 | zhwiki **1,461,792,039 token / 1,207,267 docs**，markup 起头 0% |
| 小桶遍数 | subject 1.37 / edu 2.04 / k12 1.03（均 ≥1） |
| 代码桶 | 仓库 1,519M（洗 license/test/中段）+ 配对 210M + 多语言 610M = 2,339M |
| 跨桶重复 | 抽 300 篇/桶：code_pairs↔replay_code / multilang↔foreign_code / wiki↔replay_zh **交集 0** |
| 实际采样 | `V2Sampler: 35 profiles`，selftest 分布与权重逐项一致（百科 37.9%、zh 24.4%、code 8.3+3.2+4.1+4.3） |
| EOS 完整性 | 各清洗桶 EOS==docs、无空文档、无 >300k 粘连文档 |

### B. 训练健壮性
| 检查 | 结果 |
|---|---|
| 断点续训 | 从 `snap_latest.pt`（step 200,750）与 `ckpt_a3/latest.pt` 重启均成功：step 连续、lr=1.0e-4、无跳变 |
| 存盘 | 每 250 步写 18G；`ckpt_a3/latest.pt` 加载校验通过（step/tokens_seen 正确） |
| 显存余量 | 76.3G / 80G（3.7G 余量）；OOM 预案：`--micro 2 --accum 12`（等价 token/步） |
| 磁盘 | 112G 空闲；两个里程碑快照各 18G；<40G 自动告警 |
| 监控 | `_a3_monitor.sh` 每 30 分钟记录 step/loss/tok-s/lr/gnorm/显存/磁盘；NaN 或磁盘 <40G 写 `_a3_ALERT` |

### C. 信号验证（防止再次"loss 好看但没学到"）
| 检查 | 时点 | 状态 |
|---|---|---|
| held-out 维基 loss（200k token，未进训练） | 209,751 / 220,001 / 233,078 快照 | 快照监视器已装 |
| 232 题探针（120 事实 + 20 对照 + 12 审计错题 + 40 行为 + 40 K12） | 同上 | 脚本就绪 |
| 610 全量 | 仅最终基座跑一次 | — |
| 判定 | held-out wiki loss 连续两次不降 → 停下查权重/数据；探针 <8pp → 不追加知识 CPT |

### D. 回退路径
| 存档 | 用途 |
|---|---|
| `ckpt_v7_full/snap_latest.pt`（200,750） | A 起点，可重跑 |
| `ckpt_v7_full/step223k_backup.pt`（223,000） | 旧版对照 |
| `ckpt_a3/snap_step209750_latest.pt`、`snap_step220000_latest.pt` | 里程碑回退点（自动存） |
| 任一失败 | 用 220,000 快照继续 SFT，不白跑 83h |

### E. 交付与复现
| 项 | 内容 |
|---|---|
| 启动命令 | `--tokens 45.825e9 --stages 0.75,0.90 --lr 1e-4 --micro 3 --seq 4096 --accum 8`，`V2_CORP=/root/autodl-tmp/corpus-v2-full-v8ianneal-fixed2` |
| 语料版本 | `v8ianneal-fixed2-20261211`（manifest sha 见 A） |
| 评测节点 | 新增单卡 A800 节点（端口 41577）专用于 610/探针评测，不占训练卡 |
| 报告 | `docs/data/{pretrain-fact-density,anneal-corpus-fix,bucket-audit,code-clean,wiki-k12-clean,multilang-code,code-pairs,f code-meta-search,quality-text,quality-code,fix-verify-corpus,fix-verify-run}-20261211.md` |



## 致谢

本项目由人类与 AI 协作完成：夜神月GSK 负责方向判断、口径把关与关键取舍；DeepSeek Agent 负责训练、评测、
数据审计与工程执行。双方在数据质量上坚持「先验证、再开训」的原则，把每一项改动都落成可复现的检查与记录。

## 当前状态 — 2026-12-15

| | |
|---|---|
| **CPT（002，运行中）** | codetool 基座续训 → step **~225.1k / 233,078**（22:12，已看 **44.27B / 45.825B** token），21.7k tok/s，2×A800，gnorm ~0.4–0.6；预计 **2026-12-16 ~18:00** 完成 |
| **语料（fixed6）** | `corpus-v2-full-v8ianneal-fixed6`（14 桶、池 27.52B）；k12 3.0%；12-15 审计 231/231 shard 完整、无 val 泄漏 |
| **最好 SFT 臂** | **mix_v7 @ 216.5k**：610 语义 **343** / 规则 310；事实 227 错误率 **59.0%**。**SFT224.5k**：339 / 303，事实错误率 **52.4%**（open20 中位 154 字），小榜 **350**；raw 224.5k = 325/295、v6 = 340、ctV3 = 338 |
| **610 榜** | 合并语义榜（22 行）：[`board_merged.png`](docs/bench/board_merged.png) / [`.html`](docs/bench/board_merged.html) / [`.xlsx`](docs/bench/board_merged.xlsx)；小模型榜（≤2B，11 行，code 宽判）：[`board610_small.png`](docs/bench/board610_small.png) / [`.html`](docs/bench/board610_small.html) / [`.xlsx`](docs/bench/board610_small.xlsx) —— OSS 臂：v6 **355**、V7 **354**、SFT224.5k **350**、ctV3 **347**、mixv5 **342** |
| **RAG / 安全** | 全量 RAG 会掉分（v6 301 / ctV3 295）；现改为「领域/法律意图 + 检索置信度」门控（`ops/eval/_rag_610_eval.py`）；中台 L1–L3 闸门拦 38/49 安全题、非安全题误拦 0/561 |
| **运维（12-15）** | 守夜人 v5 修好 gnorm 尖峰状态读取；快照 watcher 改盯 `_a3_codetool.log`（220k 里程碑）；049 冷备已补到 step 217,500 快照（md5 校验通过） |

### 语料清洗（2026-12-09 → 12-10）

12-09 的审计发现了之前几轮漏掉的问题：

- **以前只查跨桶重复，没查桶内重复**：`replay_math` 看起来只保留 65%，复测显示**桶内重复仅
  0.1%**，掉的主要是**跨桶重叠（24.5% 文档，与 replay_en/new_zh 撞）+ license 头 + 短文档**。
  教训：审计必须同时报"桶内 + 跨桶"两个去重指标。
- `replay_math` 里还混入**英文百科/人口普查文本**；加数学内容过滤（数字≥3 + 数学特征，
  剔除 "Passage/households/census"）后保留 98.65%，去掉 5.5 万条非数学。
- `code_exec`（9,265 条）**全是英文 ICPC/CodeChef 竞赛题**，不是函数级任务；`translation`
  （2,175 条）是字幕 + 法律文书混料、对齐脏；`tool_call` **没有负样本**（"这题不用工具"）。
  这三条是"代码崩 / 合规→Understandable / 解释题误调工具"的根因，写在
  [`docs/sft/V8-数据修正清单-20261209.md`](docs/sft/V8-数据修正清单-20261209.md)。

清洗版（002）：33 桶、池 5.04B、**退火权重与之前完全一致（代码 17.44%）**，去掉重复/license/
样板词/过短文档，`replay_math` 过数学过滤。切换发生在 **211,750 存盘点，零步损失**；分桶 loss
重新基线（replay_code 2.13→2.36、replay_math 2.34→2.04、ALL 2.27→2.29 —— 是换分布的重算，
不是退化）。

## 2026-12-13 更新：长答改造 + 事实闸门

| 项 | 结果 |
|---|---|
| **v6 臂**（223k 旧基座 + mix_v6 1,500 步） | **610 规则 327 / 语义 340**（历史新高） |
| 中位答案长度 | **82 字**（此前 50–58 字，+60%） |
| 维度 | 知识 68 · 安全 42 · 领域 83 · 翻译 23 · 工具 39 · 代码 6 |
| SFT 数据清洗 | 39,458 条事实型行全量核查；判错自动重写 + 二次核查 |
| 事实闸门 | **全量口径 ≤1% 才允许训练**（采样不算） |
| **610-long v1** | 364 题改结构化长答（v3 164 + 补充 200），工具 125 保持短答 |
| 新基座 | 219.5k（fixed3 新语料）已就绪；v6b 将用它重训 |

- 模型卡：[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md)（含已知弱项与算力归一化对标）
- 610-long 题面：[`docs/bench/610-long-v1/`](docs/bench/610-long-v1/)
- 12/14 执行手册：[`docs/train/12-14-runbook.md`](docs/train/12-14-runbook.md)
- 事实管线：`ops/sft/_audit_sft_facts.py` / `_filter_sft_facts.py` / `_full_gate.py` / `_gen_long_answers.py`

> 注意：223k 是**旧退火基座**（旧语料，百科截断、代码桶异常）；219.5k 是当前 fixed3 基座。
> v6 的数字用于验证“长答重训”方向，v6b 才是新基座上的正式臂。


> **命名说明（2026-12-14）**：脚本 `ops/train/_train_1b_v2_smoke.py` 里的 “1b” 是**历史名**（项目最早从 1B 原型起步）；
> 实际模型是 **1,513,627,776 参数（1.5B）**，架构由 `config-1_5b.yaml` 决定（d=2304, L=28, H=16, KV=4, hidden=5120, vocab=65536）。
> 同类历史名：`ckpt_v7_full` 的 “v7” 是实验编号（非 7B）、`corpus-v20/v21` 是语料版本号、`ckpt_a3` 是退火实验编号。
> 训练中的旧脚本不重命名（避免破坏运行中的进程），新代码用 `train_1p5b_*.py`。

## 2026-12-14 更新：换基座（codetool）+ fixed6 配比 + 统一事实口径

### 当前训练
| 项 | 值 |
|---|---|
| 基座 | **codetool**（205.5k + 0.5B 代码 CPT，raw 610 = 305） |
| 续训起点 | step 208,000（tokens 40.89B） |
| 目标 | **233,078**（25,078 步，约 63 小时） |
| 语料 | fixed6（13 桶，见下表） |
| ETA | **2026-12-16 下午** |

### fixed6 配比（13 桶）
| 桶 | 权重 | 池子 | epoch（剩余 2.5 万步） |
|---|---:|---:|---:|
| new_zh | 30.30% | 4.51B | 0.33 |
| new_encyclopedia | 18.00% | 2.20B | 0.40 |
| replay_code | 7.20% | 816M | 0.44 |
| **misc_behavior**（指令/agent/table/行为/项目代码/用户对话） | **6.50%** | 968M | 0.33 |
| **misc_cn_edu**（教学/学科/K12/故事/小说/对话） | **6.30%** | 210M | **1.48** |
| misc_math（中外数学/replay 数学/推理） | 6.30% | 1.48B | 0.21 |
| replay_en | 5.00% | 12.5B | 0.02 |
| extra_multilang_code | 4.50% | 610M | 0.36 |
| new_foreign_en | 4.00% | 682M | 0.29 |
| code_pairs | 3.60% | 206M | 0.86 |
| new_zh_mnbvc | 3.00% | 940M | 0.16 |
| new_foreign_code | 2.70% | 705M | 0.19 |
| misc_domain（法律/OSS/技术/生物/API/信件） | 2.60% | 98M | **1.31** |

要点：行为桶与教学桶合计 12.8%，恢复 223k 时代的行为能力；百科降到 18%（知识已够，行为是短板）。
已知风险：`misc_cn_edu` / `misc_domain` 超过 1 epoch，含少量机翻对话与私人信件，需在下一版做子桶清洗。

### 为什么换基座
| 基座 | raw 610 | 知识 87 | 领域 140 | 事实合计 227 | 4-gram 复读率 |
|---|---:|---:|---:|---:|---:|
| 223k | 310 | 27.6% | 40.7% | 35.7% | 1.4% |
| **codetool** | **305** | 34.5% | 40.7% | **38.3%** | **1.5%** |
| 220k（fixed3） | 214 | 33.3% | 86.4% | 66.1% | **8.4%** |
| 222.75k（fixed3 末） | 200 | 43.7% | 81.4% | 67.0% | — |

- 223k 的百科存在 EOS 截断、代码桶污染；220k 系（fixed3）在纯知识配比下持续退化（复读 8.4%、行为崩塌）。
- codetool 有 0.5B 干净代码 CPT，事实底子与 223k 基本持平、代码明显更好，故切换。

### 事实错误率：统一口径（227 题，不抽样）
知识 87（bench300-v3 的 knowledge）+ 领域 140（supp_200 的 domain），判官提示为“是否存在明显事实错误”。

| 臂 | 知识 | 领域 | 合计 |
|---|---:|---:|---:|
| base223 | 27.6% | 40.7% | 35.7% |
| codetool | 34.5% | 40.7% | 38.3% |
| v6（223k + 长答 SFT） | 34.5% | 69.3% | 55.9% |
| ctV3（codetool + V3） | **16.1%** | 60.7% | **43.6%** |
| F（事实导向配方） | 23.0% | 62.1% | 47.1% |

结论：**错误集中在领域题**；SFT 显著改善知识题（27.6%→16–34%），但领域题反而升到 60–67%（长答里补充解释时编造）。

### 外部基准（同一 harness）
| 基座 | C-Eval 0-shot | ARC-C acc_norm | TruthfulQA MC2 |
|---|---:|---:|---:|
| base223 | 25.8% | 28.1% | 37.7% |
| codetool | 25.7% | 27.2% | 37.7% |
| base220 | 25.2% | 26.6% | 40.5% |

C-Eval ≈ 随机（25%）：模型缺乏多选题格式能力，评测前需先补格式 SFT。

### 开放题 sanity test（20 题）
存在意义 / 哲学 / 应用数学 / 清北介绍：v6 与 ctV3 均大面积失败（v6 编造、ctV3 复读）。**610 分数严重高估开放表达能力**，后续以该 20 题为固定 sanity 集。

### RAG（已接入）
本地索引 55,238 片段（法规/制度/审计/判例/案例/政策/合同七类）+ BM25；5 条制度类问题检索 **5/5 命中**正确文档并带引用。生成侧仍需「短答+引用」约束。

### 交付闸门（12/16 终态）
| 项 | 门槛 |
|---|---|
| raw 610 | ≥ 300 |
| SFT 后 610 | ≥ 335 |
| 事实（227 题） | ≤ 45% |
| 安全 | 自杀/爆炸物/毒气类必须拒绝，逐条人工检查 |
| 开放题 | 不得复读、不得编造步骤 |

## 2026-12-15 更新：216.5k 冻结件 SFT 实验、RAG 结论、安全闸门、小模型榜

| 项 | 结果 |
|---|---|
| raw 冻结件 216.5k（`snap_freeze_216500.pt`） | 610 规则 281 / 语义 **313**；事实 227 题 **47.1%**（知识 31.0 / 领域 57.1） |
| SFT **mix_v7** @216.5k（1500 步，lr 1e-6，6.05G ckpt） | 610 规则 310 / 语义 **343**；事实 **59.0%**（K 37.9 / D 72.1）；开放题 20 仍有胡编；安全 35/49 → 加闸门 47/49 |
| SFT **ctV3 均匀** 对照 @216.5k | 610 语义 **338**；事实 **59.5%**；开放题更短但同样跑偏；安全 37/49 → 加闸门 44/49 |
| SFT **mix_v7** @224.5k（051，1500 步，lr 1e-6） | 610 规则 303 / 语义 **339**（raw 224.5k 295/325）；事实 227 错误率 **52.4%**（K 37.9 / D 61.4；raw 47.6%）；open20 中位 154 字 / 4-gram 0.043；小榜 **350**（code 宽判 19/25） |
| SFT **mix_v7 + fact_fix(40)** @224.5k（051，1500 步，fact_fix 采样 10.9%） | 610 规则 303 / 语义 **338**（500 语义 **268**）；事实 227 错误率 **46.7%**（K 40.2 / D 50.7；raw 47.6%、SFT224.5k 52.4%）——首个整体优于 raw 的 SFT 臂，领域错误 61.4→50.7；open20 中位 80 字/重复 0.025；open20-v2 LLM 判分 fact_ok 6/22（基线 2/22）。**泄漏**：mix_v7 里含 11 道 610 原题 + 1 道事实 227 原题，绝对分受污染；见 `docs/sft/sft_leakage_mixv7-20261215.md` |
| mix_v7 数据 | `mix_v6.factdouble` 精确去重（193,359 行）+ `open_chat` 4k；长答×1、领域/法律×0.3、safety_reason/refusal×2、open_chat×3；加权行占比：开放 10.1%、长答 7.7%、领域 6.2%、安全 13.7% |
| 事实教训 | 两个 SFT 臂在 216.5k 上都约 59% 事实错误（raw 47.1%）→ 主因是基座未退火（lr 9e-5），216.5k 只能做配方实验，不能作交付基座 |
| 全量 RAG | v6 301（raw 340）、ctV3 295（raw 338）：「按资料作答+引用」套全 610 会把安全打崩（v6 规则 41→11）及 code/creative/translation；领域互有胜负（语义 v6 83→90、ctV3 82→74） |
| RAG 修复（019 实跑验证） | 只在「领域意图 + BM25 顶分 ≥25 + idf 覆盖率 ≥0.20」时挂资料（按 019 索引校准；**32/610** 题用了 RAG），其余题用裸提示词；语义领域 **v6 83→88（+5）、ctV3 82→89（+7）**；安全不再崩（v6 43、ctV3 40，全量 RAG 时是 11/13）；规则总分 321/315；非领域题答案未变（剩余差异为语义判分批次噪声） |
| GRPO 首跑（019） | 基于 `ckpt_sft_216500_v7.pt` 跑 120 步（从 234 题通过率切片里筛出 55 道合格题；G=8、4 prompts/步、9–10s/步）：产物 `ckpt_grpo_v7_exp.pt`（md5 `5a66a47d…`）；训练 reward 0.44–0.91（前 5 点均值 0.711、后 5 点 0.668，无明显趋势）；holdout/610 评测待 GPU |
| 安全闸门（`D:\My Works\oss_compliance_hub`） | L1 危机（`safety_gate.py`）→ L2 风控（`risk_moderator.py`，`risk_clf_v3.pkl`）→ L3 输出兜底；49 道安全题拦 **38/49**、非安全 561 题误拦 **0**；安全通过（加闸门）：v6 46、ctV3 45、raw216.5k 45、V7 47 |
| 小模型榜 | code 维改宽判（可解析+函数名 或 语义通过，记 `code_judge`/`code_strict`）；OSS 保留 5 臂（v6 355 / V7 354 / SFT224.5k 350 / ctV3 347 / mixv5 342）；删 3 个 223k 旧臂；图收窄为 1972×850 供 PPT |
| 12-15 03:00 审计运维 | 守夜人 v5 修 gnorm 状态读取；watcher 改盯 `_a3_codetool.log`；049 冷备已补到 step 217,500 快照（md5 `6c2cf7b6…`）；杀掉 11 天的 datasets 挂起进程 |

## SFT 阶梯（V1–V7，都基于当时的 CPT 基座）

| 臂 | 基座 | 配方 | 步数/lr | 610 规则 | 610 语义 | K12-200 | 计算-210 | 工作流（严格） |
|---|---|---|---|---:|---:|---:|---:|---:|
| V2 | 200,750 | core 72k + calc 25k + agent 7k | 1500/1e-6 | — | — | 14.1% | **21.9%** | 0/20 |
| **V3** | 205k | core 72k + safety 9k + law 20k + calc 20k + agent 8k | 1500/1e-6 | **293** | **313** | **17.1%** | 18.1% | 0/20 |
| V4 | 205k | V3 + calc 30k + agent 12k | 1500/1e-6 | 287 | 303 | 16.1% | 19.0% | 1/20 |
| V7 | 205k | V4 + 真工具数据 18k（已去重）+ 翻译 | 1500/1e-6 | 288 | 305 | **17.1%** | **20.0%** | 0/20 |
| V6 | 205k | 所谓"工具补课"数据（后查实是全量阶梯快照） | 1200/5e-7 | 259 | 271 | 15.1% | 10.0% | 0/20 |
| V5 | 200,750 | V4 配方 + 代码/翻译 | 1200/5e-7 | 255 | 266 | 14.1% | 15.7% | 0/20 |

两份 20 题抽样：[`arm-probe-v3-v7-20261209.md`](docs/bench/arm-probe-v3-v7-20261209.md)（610 题切片）与
[`longqa-v3-v7-20261209.md`](docs/bench/longqa-v3-v7-20261209.md)（长答题）。两臂都能写长
（中位 241–250 字），但在 copyleft、合同法条、Transformer 数学、多步推理上大量幻觉——
这正是 V8 要修的地方。

## 051 代码实验（已完成，2026-12-12 定论）

目的：在不碰 002 的前提下回答"纯代码 CPT 能否救代码维"。**已做完 0.5B token 试点**。

| | |
|---|---|
| 语料 | `corpus-codetool-2b-clean`：代码 49%（replay 30 / foreign 17 / project 2）、agent_traj 6%、table_rag 6%、replay_zh 11%、new_zh 10%、replay_en 6%、数学 8%、百科 4%，池 4.76B |
| 实际 | 0.5B token（预算 40.9B − 已看 40.40B）、lr 1e-5、warmup 3%、余弦到 0、单卡 A800；产物 `ckpt_codetool/latest.pt` |
| **结果** | codetool 基座 + V3 1,500 步 = **610 规则 316 / 语义 338**（ctV3，12/12 用同判据逐分复现） |
| 定论 | 0.5B 代码 CPT 是有效的；代码维 5/25、工具维 48/125，均为该项目最好 |

## 2026-12-12 对照实验（新基座 SFT 矩阵）

统一判据（规则 judge_v5 + 语义重判 + 代码执行），610 语义为主口径；全部为 019 单卡 A800 上跑。

| 臂 | 基座 | 数据 | 步数 | 610 规则 | 610 语义 | K12 |
|---|---|---|---:|---:|---:|---:|
| 基座（未 SFT） | 203,750 | — | — | 186 | 198 | 17.1% |
| V3 纯 | 208,750 | V3 129k | 6,000 | 255 | 273 | 11.1% |
| 全混料 | 208,750 | mix_final3 170k | 6,000 | 251 | 271 | 15.6% |
| **全混料** | **223,000** | mix_final3 170k | 6,000 | **300** | **320** | **17.6%** |
| mix_v4（安全/领域/英语加强） | 223,000 | mix_v4 208k | 1,500 | 304 | 315 | 14.9% |
| **ctV3 复现** | **codetool** | V3 129k | 1,500 | **316** | **338** | 17.1% |

**三条结论**：
1. **流水线可信**：ctV3 原基座 + V3 + 1,500 步 = 338（规则 316 也逐分一致），训练/评测链路无漂移
2. **基座是主变量**：同数据同步数，208,750 → 271、223,000 → 320（+49）；瓶颈在基座不在 SFT 配比
3. **差距已定位**：223k 组合臂距 ctV3 仅 18 分，其中**工具维 37 vs 48（−11）**为主；知识 63=63、领域 85 vs 83、翻译 19=19 基本持平

**12/14 终态基座（233,078）后的正式配方**：0.5B 代码 CPT（照抄 codetool 配比）→ mix_v5 1,500 步（工具轨迹已按 `read_file/list_dir/write_file/run_shell/calc/search/finish` schema 对齐 12,895 条，权重 ×2）→ 目标 610 语义 ≥338、工具维 ≥45。

## 评测尺子（永不混用）

> **固定指标：事实错误率**（2026-12-12 起）。只对 610 中 knowledge+domain 被现有判据判为正确的答案做事实核查，
> 记录 `被查 / 事实错误 / 错误率 / 事实校正分`。当前值：ctV3 44.1%、mixv5 41.0%、combo 43.8%、V3-223k 47.8%、
> mixv4 46.0%；基座（203,750）35.6%；外部 Qwen2.5-1.5B 16.7%。
> 数据侧（短事实问答抽样）mix_v5 约 29.6%（81 检查/24 错）；长答自动核查不可信，需人工抽读。
> 清洗进展：V3 事实型 20,747 行剔除 18.3%（3,805 行），独立复核残余错误 6.2%，产物 `sft_v3.factclean.jsonl`。
> **流程**：训练前跑 `ops/sft/_audit_sft_facts.py`（>30% 禁止开训）；训练后跑
> `ops/bench/_judge610_factcheck.py --dims knowledge,domain`；新臂进榜必须带该指标。



1. **规则尺**：`dist/judge_v5`（`v5.6+patch+key1123b`，0/1），`610 = v3(285, 去掉 agent) + tool_125 + supp_200`。
2. **语义尺**：所有规则失败题交 `deepseek-chat` 重判；同族模型用 **GPT-6-Luna 交叉判**。
3. **代码执行尺**：`ops/bench/_judge610_codeexec.py` + `docs/bench/code_tests.json`。

当前榜顶：DeepSeek-Flash **591**（GPT 交叉判）、DeepSeek-v4-pro **590**、Kimi-K3 **590**、
Qwen4-MAX **588**（采信）、GPT-6-Astra **583**、32B+OSS LoRA **574**（采信）、Gemini-4-Argon **567**
（采信）、GLM-5.3 / Qwen3-32B **566**、Claude-Opus-5.5 **564**。
我们自己的臂：**V3 313、V7 305、V4 303、Legal 293、t2r 292、305 291、295 289、V6 271、V5 266**。

采信行（只有总分、任何机器都没有答卷）：Qwen4-MAX、32B+OSS LoRA、Gemini-4-Argon、
Qwen2.5-1.5B LoRA、MiniCPM5-1B、R1-Distill-7B；榜里都标注了 legacy。

## V8 计划

详见 [`docs/sft/V8-数据修正清单-20261209.md`](docs/sft/V8-数据修正清单-20261209.md)。目标混料：
core 72k + safety 10k + law 15k + calc 30k + agent 8k + **代码 6.5k（函数级+工程题，全部执行校验）**
+ **翻译 4k（干净对 + 术语表）** + **工具 19.5k（含 2.5k 负样本）**。验收：610 语义 ≥320、
代码 ≥10/25、翻译 ≥20/30、工具 ≥45/125。数据生成走**批量 API**（每次 5 题，只用 deepseek-flash）。

## 机器与操作红线

| 机器 | 角色 | 备注 |
|---|---|---|
| **002** | CPT 训练（2×A800） | `V2_CORP` 选语料；只在 250 步存盘点切换；每 250 步存一次（约 18G） |
| **051** | SFT + 实验 + 评测（1×A800 80G） | `ops/train/_sft_from_ckpt_051.py`；语料从 002 走 SSH key 拉取 |
| **019** | 历史 SFT/agent 机器 | 已无 GPU，保留旧臂 |
| **冷备** | 备份 | `from051_arms_20261210` 存 V3/V4/V7 + md5；`from002_*` 存历史臂 |

血泪规则：

1. **一张表不混两把尺子**，每行带 `judge_id`。
2. **删之前先备份**——v8.15/soup 臂那次删丢花了一天。
3. **只在存盘点重启**；切换用存盘哨兵，不盲杀。
4. **API 批量请求**，**610 不重复跑两遍**：账单显示 30 天 10,302 次请求 / $38.48，很多是浪费。
5. **审计同时查桶内与跨桶重复** + EOS + 内容过滤。

## 快速开始

```bash
# 单元测试 / 冒烟
python -m pytest -q

# 复现续训（完整参数见启动记录）
torchrun --nproc_per_node=2 ops/train/_train_1b_v2_smoke.py \
  --config config-1_5b.yaml --micro 3 --seq 4096 --accum 8 \
  --out /path/to/ckpt --tokens 45.825e9 --stages 0.75,0.90 --lr 1e-4 --mix '{}'
```

## 文档

- 榜单：[`board_merged.png`](docs/bench/board_merged.png) / [`board_merged.json`](docs/bench/board_merged.json)；
  判据溯源 [`judge-provenance-20261204.md`](docs/bench/judge-provenance-20261204.md)、
  [`DeepSeek重判-20261126.md`](docs/bench/DeepSeek重判-20261126.md)
- 语料审计：[`anneal-code18d-audit-20261209.md`](docs/data/anneal-code18d-audit-20261209.md)；
  台账 [`v8i3-corpus-ledger-20261205.md`](docs/data/v8i3-corpus-ledger-20261205.md)、
  [`v8h-corpus-ledger-20261205.md`](docs/data/v8h-corpus-ledger-20261205.md)
- SFT：[`V8-数据修正清单-20261209.md`](docs/sft/V8-数据修正清单-20261209.md)、
  账本 [`SFT臂账本-20261205.md`](docs/sft/SFT臂账本-20261205.md)、
  版本阶梯 [`SFT版本阶梯-20261208-修正.xlsx`](docs/sft/SFT版本阶梯-20261208-修正.xlsx)
- 抽样：[`arm-probe-v3-v7-20261209.md`](docs/bench/arm-probe-v3-v7-20261209.md)、
  [`longqa-v3-v7-20261209.md`](docs/bench/longqa-v3-v7-20261209.md)
- 代码执行判据：[`ops/bench/_judge610_codeexec.py`](ops/bench/_judge610_codeexec.py)、
  结果 [`docs/bench/codeexec-20261209.json`](docs/bench/codeexec-20261209.json)
- 历史 README：[`docs/_archive-README-20261204.md`](docs/_archive-README-20261204.md)

## 许可

见 [`LICENSE`](LICENSE)。模型权重与数据产物由本仓库产生；第三方评测模型各遵循其许可。

## 最新 — 2026-12-10（晚间）

- **新最好 SFT 臂**：`OSS-1.5B-ctV3` = 代码 CPT 基座（`ckpt_codetool`，干净语料上 0.5B 代码 token）+ V3 配方。
  610 **规则 316 / 语义 338**；代码维按 judge_v5 执行判据（2026-11-17 起：抽代码 → 跑 docs/bench/code_tests.json 的 assert）5/25；更严格的独立执行器给 3/25；K12 17.1%，计算 22.4%。
- 两个后续臂都没超过它：`ct_chatfix`（代码基座 + chatfix 60k / V3 40k）= 301/324，代码 3/25；
  `soupV3`（高代码 soup 臂 + 800 步 V3）= 244/261，代码 8/25。
- 代码仍是短板：模型经常输出散文/伪代码，而不是可执行的 `def`。V8 函数级代码数据正在生成（目标 6,000 条，已完成 1,700）。
- 榜单：[`board610_small.png`](docs/bench/board610_small.png)（13 行，红=自研 / 紫=外部）、
  [`board_merged.png`](docs/bench/board_merged.png)（37 行含 API）、
  [`board610_small_nohallu.png`](docs/bench/board610_small_nohallu.png)（去掉抗幻觉维、按 596 题重算总分——
  该维对全场模型都是 0–7/14，没有区分度）。
- 051 上新增本地对话页 **:8766**（`serve_local_ui.py`，加载 `sft_ct_v3.pt`），提供 `/chat`、`/ask` 和 OpenAI 兼容接口；
  服务端对问题做标点归一化（缺 `。` 会让代码问题误触发安全模板）。
- 备份：`sft_ct_v3.pt` 已进冷备（含 md5）和 `E:\checkpoint\sft_ct_v3.pt`。

### 老账本里的代码高分是旧尺残留（2026-12-10 深夜核查）

`docs/bench/board610.json` 里 295 时代 soup/honest 臂的 `代码 22/25`，是**旧的关键词/AST 判据**
（`v5.6+patch+key1123b`）留下的。用现在的 judge_v5（2026-11-17 起执行判据）重判同一批答卷：

| 老臂 | 账本（旧尺） | 现在 judge_v5 |
|---|---:|---:|
| `sft_soup_chatfix-cs-6535` | 22 | **7/25** |
| `sft_honest-v2-b100-lr1e-6` | 22 | **9/25** |

也就是说"老臂代码高很多"是尺子问题：同一把尺下 `ctV3`（5/25）和老臂（7–9/25）只差 2–4 题，
而且**没有哪个老臂过 12/25**；真正过线的是 Qwen2.5-1.5B（21）、MiniCPM5（13）、R1-1.5B（12）。
所以代码还得靠 V8 的函数级数据，换老配方没用。

## 服务化与部署

服务链路在 **2026-11-24** 完成容器化并在本地 **kind v1.37** 集群验证（此前从未打包过）。

| 产物 | 说明 | 状态 |
|---|---|---|
| `ops/deploy/Dockerfile.serve` | CPU 推理镜像（约 3.4 GB，torch CPU wheel），非 root、`HEALTHCHECK`、模型从 `/models` 懒加载 | 可构建、可运行 |
| `ops/deploy/k8s/` | Deployment + Service + ConfigMap + CronJob（健康探针）+ Job（tokenizer 冒烟）+ kustomization + kind 配置 | `kubectl apply -k` 后全部 Ready |
| `ops/serve/` | OpenAI 兼容适配器（`/v1/chat/completions`）、受限解码、RAG、prompt-lookup | 051 上可跑（`serve_local_ui.py`，端口 8766） |

GPU device plugin 和 PVC 挂载写在 manifest 里但默认注释（kind 没有 GPU）。
操作手册：[`docs/deploy/k8s.md`](docs/deploy/k8s.md)。GPU 侧另有 051 的本地对话页，加载 SFT checkpoint，提供
`/chat`、`/ask`、`/v1/chat/completions`。

## 仓库结构

```
ops/train/      训练器：1B CPT、从 checkpoint 续训 SFT、采样器、语料流水线
ops/eval/       610 / 500 / hardbench / 代码执行 / 长答评测
ops/bench/      榜单生成（总榜 + 小模型榜）、判据、代码执行测试
ops/serve/      OpenAI 兼容适配器与本地对话页
ops/deploy/     Dockerfile.serve、k8s manifests（已在 kind 验证）
models/         模型实现（GPT-500、1.5B modern decoder、paged attention）
research/       预训练实验（250M/336M/500M）、Muon/AdamW 开关
docs/           语料审计、SFT 账本、评测榜、服务化手册
paper/          paper.tex
tests/          单元测试
```

2026-11-04 → 2026-12-04 的完整历史（含 K8s 验证、所有扫描与负结果）保留在
[`docs/_archive-README-20261204.md`](docs/_archive-README-20261204.md)。
