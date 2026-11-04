# 从零训练一个 Transformer

不用任何建模框架：分词器、注意力、优化器、数据管线全部手写，
从 1,295,872 参数的小玩具一路做到 **1.5B** 参数。

> **口径（2026-11-05 定稿，架构已锁死）**：主实验是 **1,513,627,776**
> （`d2304 / L28 / h16 / kv4 / hidden5120 / max_seq 4096`），预算 **45B token**。
> 历史文档里的 1.2207B（d2048/L28）、1.171B（L24/kv2）与 1.03B（d1536/L32）都是**旧口径，已作废**。
> 结构唯一来源是 `config-1_5b.yaml` 的 `model:` 段，训练器启动时读取（`_model_arch()`）。
> **当前事实基线（唯一真相）= `docs/事实基线与口径.md`**；本轮逐处改动见 `docs/文档对齐报告-20261105.md`。
>
> **每一个数字都有出处**：`docs/*.md` 是结论页，`docs/evidence-*/` 是原始 JSON，
> `ops/**` 是可重跑的脚本。没有出处或两次口径对不上的数字，不写进本文档。

---

## 一、主实验：1.5B 架构与训练配置

| 项 | 值 |
|---|---|
| 参数量 | **1,513,627,776**（`tests/test_config_1b.py` 现算断言）|
| 形状 | `GPT500(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120, max_seq=4096, modern=True, tie=True)` |
| FFN / 归一化 / 位置 | SwiGLU；RMSNorm + QK-Norm；RoPE；绑定词嵌入 |
| 优化器 | AdamW fused，β=(0.9, 0.95)，wd 0.1，clip 1.0 |
| 精度 | bf16 autocast + fp32 master weights |
| 学习率 | 3e-4，warmup 2000，**WSD 调度**（`stages: 0.75,0.93`：base 75% → mid 18% → decay 7%）|
| 全局 batch | **micro 3 × seq 4096** × accum 1 × **world 2** = **24,576 token/步**（每卡 12,288）。与旧 `micro 6 × seq 2048` **乘积不变**，所以 LR 3e-4 / warmup 2000 的标定点**不用重调** |
| 目标 | **45B token**（数据参数比 **29.7×**，**有意过训练**；30B 时是 19.8×，Chinchilla 最优约 20×）|
| 步数 | **1,831,054**（45e9 ÷ 24,576；30B 时的 1,220,703 是旧值）|

### 吞吐与成本

**计划配置是双卡 + 全部优化**（2×A800 PCIe，DDP，`TRAIN_COMPILE=1`）。

| 项 | 值 | 口径 |
|---|---|---|
| 显存/卡 | **67.7 GB** | **实测**（seq4096×micro3 与 seq2048×micro6 **完全相同**）|
| 双卡吞吐 | **17,229 tok/s** | **实测**（200 步，**仍在爬坡**）|
| 旧单卡吞吐 | 14,525 tok/s | 实测（seq2048×micro6）|
| `torch.compile` + DDP | **可用** | 双卡已验证 |
| 双卡推算 | **23,821 tok/s** | **推算**（单卡 14,525 × 1.64）|
| 45B 排期 | **21.9 天 / ¥5,772** | 基于 23,821 **推算**，**待稳态实测** |

> **注意口径**：17,229 是实测但还在爬坡；**23,821 与 21.9 天/¥5,772 都是推算**，开训前要用稳态实测复核。
> 29.7× 的数据参数比是**有意**的过训练（对推理期友好），不是配置失配。

### 优化做了什么（四处代码 + 两个环境变量）

1. **修 `Prefetcher` 死代码**：创建了却从未调用 `feed.get()` → IO 全程同步，
   且预取线程还在抢同一个 sampler（两个消费者）
2. **去掉每步 `float(loss)` 同步**：改张量累加，只在打日志时取值
3. **`cross_entropy` 分块**：8 亿个 logit 整块算会生成 3.2 GB fp32 中间量 → 按位置分块
4. **`pin_memory`**：否则 `non_blocking=True` 退化成同步拷贝
5. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`：消除 4.28 GiB 碎片
6. `TRAIN_COMPILE=1`：`torch.compile` 融合 LM head + CE，**省 14 GB 显存**

### 多卡的两个坑

- **`NCCL_P2P_DISABLE=1` 是必需的**：PCIe 版 A800 无 NVLink，默认 NCCL 会尝试 GPUDirect P2P
  然后**死等**（两进程各 100% CPU 空转、GPU 显示 100% 但一步不动）
- `torch.compile` + DDP：**双卡已验证可用**（2026-11-05 冒烟，能跑到 step 50 以上不 hang）

---

## 二、语料现状

### 规模

| 项 | 值 |
|---|---|
| `corpus-v20` | 62 GB · 78 个 profile |
| `corpus-v21` | 26 GB · 23 个 profile（新切语料）|
| 分片总体积 | **87.1 GiB**（uint16，约 46.8B token 容量上限）|
| 掩码 | 84 个目录（两阶段 Jaccard 去重 + 分位数质量闸）|
| 验证集 | `val/v21b` · 186,133 篇 / 97.09M token（**已从训练排除**）|

### 配额 v14（19 桶 · 严格合计 100%）

| 桶 | 占比 | 45B 下配额 | 可得 / 状态 |
|---|---:|---:|---|
| `code` | 28.00% | 12.600B | 11.27B ✅ |
| **`ultrafine_zh`** | **19.17%** | **8.627B** | chinese-fineweb-edu（已下 15 GB → 8.7B）✅ |
| `zh_web` | 15.45% | 6.953B | 12.69B ✅ |
| `math` | 10.00% | 4.500B | 3.58B ✅ |
| **`books_zh`** | **8.50%** | **3.825B** | 1.56B 🟡 需补约 1.9B |
| `en_other` | 5.00% | 2.250B | 2.45B ✅ |
| `wiki` | 4.00% | 1.800B | 1.13B 🔄 补 zhwiki dump |
| `annual_report` | 1.30% | 0.585B | 0.39B 🔄 |
| `zh_misc` | 1.25% | 0.563B | 0.37B ✅ |
| `judgement_zh` | 1.20% | 0.540B | 0.40B ✅ |
| `zh_pro` | 1.15% | 0.518B | 0.35B ✅ |
| `cot_math` | 1.00% | 0.450B | 0.36B ✅ |
| `ind` | 1.00% | 0.450B | 0.31B ✅ |
| `parallel_zh_en` | 0.73% | 0.329B | 1.47B ✅ |
| `dialog` | 0.70% | 0.315B | 0.20B 🔄 |
| `std_gov` | 0.50% | 0.225B | **0** ⚠️ 未抓 |
| `novel` | 0.50% | 0.225B | 0.15B 🟡 |
| `philosophy_zh` | 0.40% | 0.180B | 0.11B 🟡 |
| `stem_text` | 0.15% | 0.068B | 0.05B ✅ |
| **合计** | **100.00%** | **45.000B** | |

**新增可得数据（已实测）**：chinese-fineweb-edu **8.7B**（中文 96.7%、uniq8 0.997、与 `zh_web` 重复 **0.0%**）、
zhwiki **3.1B**、MNBVC qa **2.5B**、年报 **1.2B**、本机法规 ZIP 9.43M ——
**合计 +15.5B，45B 只需再补 2.5B ⇒ 盈余 13B**。

**配比表（含来源与决策依据）**：`docs/配比表_v14.xlsx`（6 sheet：配比总表 / 变更历史 / 缺口与补数据计划 / 架构对比 / 评测结果 / 决策依据）

### 重复处理的三个要点

1. **books_zh 是 2.45 轮曝光**（配额 3.825B / 可用 1.56B）—— 超过 2 轮，要靠补书源降到 ≤1.5 轮。
   Muennighoff 2023：4 轮以内≈等量新数据，但收益递减
2. **重复方式比次数重要**：连续重复分片/集中重复少数样本会升 loss；
   采样器是**随机有放回**，天然把重复发散到整个训练过程
3. **zh_pro 不能提配额**：1.46 轮（0.518B / 可用 354M），可采量就那么点

### 待修：10 个 profile 无桶归属也无掩码

`guten_books`(1.61B) / `guten_phil`(108M) / `law_zh` / `law_gov` / `eng_zh` 等 10 个，
共 3.38 GiB / 1.81B token —— **建完掩码、归完桶就是白送的 1.6B 书籍语料**。
质量打分器已写好：`ops/corpus/_score_corpus.py`。

---

## 三、小模型实验线（250M / 336M / 500M）：只留结论

完整过程见 `docs/history/`。这一线的作用是**用便宜代价试错**，结论已固化进 1.5B 配方。

| 档位 | 代表臂 | 关键结论 |
|---|---|---|
| 250M（`_sft250m`）| `r22L`（20,000 步，41/58）、`r24b`（考卷 10/12）| 算术竖式从 0/8 到 39/40 是**语料问题不是模型问题**；`scratch ×3→×1` 被实测推翻（148→134/171）|
| 336M（`n336`）| `xlSFv2`（考卷 140/171）| 选择题尺子 1/40 → 3/40 → 9/40 说明**格式专项语料有效** |
| 500M（`m500l` / `S16_arms`）| **`arm6` 新卷 17.7%**（旧榜第一 S11 只有 10.7%）、`arm8` 新卷 17.4% / 维度等权 15.8% 最高 | 旧榜高分有一部分是「题目见过」——**换卷后排序全变**，这是重造 `bench300-v3` 的直接原因 |
| **500M·`bench_logic`** | arm6/7/8/11 全部 **0/16** | 多步推理是容量上限，不是配比问题 |

**三条从这一线带进 1.5B 的教训**：

1. **算术/格式能力靠语料专项，不靠加大模型**（250M 就能做到 39/40）
2. **评测卷必须零泄漏且定期重造**，否则你会照着旧榜调参
3. **「过拟合」在 SFT 阶段是真风险**（61k 条跑 3 epoch 就危险），预训练阶段不是（45B / 1.514B = 29.7× 是**有意**过训练，不是失配）

---

## 四、SFT 数据

### 规模：388,151 条（去重后）

| 桶 | 条数 |
|---|---:|
| sft_law_qa | 212,839 |
| sft_baike_long | 64,338 |
| sft_medical_qa | 60,000 |
| sft_kb_baike | 13,303 |
| sft_code_repo | 11,134 |
| sft_k12_qa | 7,075 |
| sft_code | 1,994 |
| sft_kb_facts | 1,726 |
| **sft_id_regs**（双语法规，带 citation+pasal+页码）| **4,636** |
| 其余 27 桶 | 11,106 |

### 清洗与去重（2026-11-04）

```
final4  422,235   构建完成
dedup2  415,515   修去重判据（问题前缀 + 答案前缀双判据）
final5  388,157   质量清洗 + 医疗重抽 + K12 修 bug
final6  388,151   最终去重（0.0%，全部唯一）
```

**质量审计结论**（先审计再动手）：

| 检查项 | 判定 | 处理 |
|---|---|---|
| 答案 < 30 字（31,402 条）| 🔴 真问题：`sft_kb_facts` p50 只有 13 字，教模型只会答一个词 | 删 |
| "目录型答案" | 🟢 误判：医学问答是「以下是一些方法：1. …」的结构化讲解 | 不动 |
| "格式垃圾" | 🟢 误判：代码/竖式算术本来就多标点 | 不动 |

被剔的 28,005 条短事实**存进 RAG 知识库** `docs/rag/kb_facts_short.jsonl`
（知识有用，但教模型「只答一个词」是害它）。

### 修掉的两个真 bug

1. **去重误杀 22,499 条**：原判据「prompt 前 40 字相同即丢」，而法务/法规问答天然都以
   「根据《中华人民共和国…》」起头。加 `ANSWER_PREFIX_N=80` 后找回（394,429 → 415,515）
2. **K12 prompt 缺书名**：`"第1课——具体讲了什么？"` 在历史/生物间撞车，
   7,080 条被去重砍到 1,974。加书名 + 正文定位后恢复到 7,075 条

---

## 五、评测

| 尺子 | 规模 | 现状 |
|---|---:|---|
| `bench300-v3` | 299 题 / 9 维 | ✅ 零泄漏（倒排索引 5-gram 扫过 29 桶 254,255 条，0 泄漏 / 0 疑似）|
| **`bench_logic`** | **16 题 / 16 题型** | 🆕 测 bench300 测不到的：多步代入、状态追踪、歧义、递归、自指 |
| **`bench_100_v1`** | **100 题：逻辑 40 / 法规 20 / 合同 20 / 计算 20** | 🆕 每题带 `reference`+`rubric`+`grading`，四类各有判据；法规题取自 `id_regs` 可溯源 |
| `bench_final` | 118 题 | 历史口径对照 |
| 代码评测 | 40 题（12 内置） | `ops/eval/_code_eval40.py` |
| 工具调用 | **86 题** | bench300-v3 agent 14 + bench_final agent 12 + 工具调用-分级 30 + `tool_ladder` 30 |
| **判分（现行）** | **DeepSeek 裁判**（`ops/eval/_judge_bench100.py`，约 ¥0.7/200 题） | **关键词判分已废弃**（把 0 分判成 13 分，虚高 13 倍） |

### 500M 各臂在 bench_logic 上的基线：**0/16**

| 题目类型 | 实际表现 |
|---|---|
| 农夫过河 | 编童话（「羊会对主人撒谎」），没给方案 |
| 蜡烛题 | 自相矛盾（「第一根更长，第二根更长」）+ 生造公式 |
| 汉诺塔 | 生造公式（「盘子数=汉诺塔数-1+下界+上界」）|
| 赛跑超第二名 | 「第 -6 名…我第一名的位置是第三名」|
| 代码输出 | 输出 JSON 乱码 + 伪造代码 |
| 自指悖论 | 答「这句话是真的」，推理胡说 |

**这是 500M 的容量上限，不是数据配比能救的。** 1.5B @ 45B 预计 **2–4/16**，不会是 16/16
（MiniCPM4 用了 8T token，我们是它的 **1/178**）。

> **防污染铁律**：`bench_logic` 的 16 题按 5-gram J≥0.6 强制排除出所有训练数据
> （`ops/sft/_merge_pair_v8.py` 里拦截并出报告）。否则测出的分数是背下来的，不是能力。

---

## 六、控制实验：CoT 数据有效吗

两个 500M 臂，基座同为 `M500L_S16`（509,678,080 参数，**legacy** 架构），
同样训 12,000 步：

| 组 | 数据 | 条数 | 训练 loss | **100 题得分** |
|---|---|---:|---:|---:|
| A（对照）| 现有 SFT + 印尼法规 | 392,463 | 1.030 | **0.0/100** |
| B（实验）| A + 182,691 条 CoT 数学 | 574,690 | 0.797 | **1.0/100** |

**结论：完全打平。** loss 降了但评测没动。

三个可能原因（按可信度排）：① CoT 数据是**英文数学**，评测是**中文逻辑**（领域错配）
② 只训了 **0.43 epoch**（49M / 115M token），严重欠训
③ MetaMathQA 模板化增广多，near-dup 率 8.5%

**所以这不是「CoT 无用」，是这个实验不足以判定。**

> ⚠️ 判分器第一版有严重假阳性（logic 虚报 38.8%）。加「退化检测 + 满分须命中
> ≥2 个不同关键词」后降到 15.0%。**自动判分器必须做反向测试**：
> 用乱文能否得分来验，比用标准答案能否满分更有效。
> ⚠️ 上面这些仍属**关键词判分**口径，**已废弃**：换 DeepSeek 裁判后两臂真实得分是
> **0.0 / 1.0**（`docs/两臂人工判分与结论.md`）。

---

## 七、外部语料（2026-11-04 新增，均来自 hf-mirror / OPUS）

| 类别 | 来源 | 规模 | 用途桶 |
|---|---|---|---|
| 印尼法规 | 官方 PDF 41 份（1989–2026，含 2026 年 Permen ESDM/LH-BPLH 全批）| 3,365 条 → 修复切分后 **6,046 条** | SFT `id_regs` |
| 印尼会计 | **SAK EP 全文 1,042 条 + PSAK 71 全文 596 条** | 824K / 783K 字符 | SFT `id_regs` |
| SAK 综述 | KPMG《SAK Indonesia: An Overview》2025 | 55 条 | SFT `id_regs` |
| 平行语料 | UN / OPUS-100 / MultiUN / ParaCrawl / WikiMatrix / TED2020 | ~1.1B token | `parallel_zh_en` |
| CoT 数学 | MetaMathQA-395K / MathInstruct / OpenThoughts-114k | ~500M token | `cot_math` |
| 高质量中文 | **chinese-fineweb-edu**（opencsg，已下 15 GB；edu 分类器筛过）| **8.7B token**（中文 96.7%、uniq8 0.997、与 `zh_web` 重复 **0.0%**）| `ultrafine_zh` |
| 裁判文书 | MNBVC law（75 个 gz / 4.06 GB，自带段落级去重标记）| ~4.2B token 全量 | `judgement_zh` |

**印尼语料全部已译中文**（4,347 + 604 条，62.8 万输出 token），
每条带 `citation / pasal / year / source_pdf / page` 可溯源到 PDF 页码。

---

## 八、质量与去重（设计已完成，逐步落地）

完整设计见 `docs/多层次去重与质量排名-设计.md`。

**四层去重**：L1 文档级精确 → L2 段落级跨文档 → L3 文档级近似（MinHash+LSH）→ L4 跨 profile

**质量排名**（六维打 0–100 分，替代现在的二元闸）：
长度合理性 / uniq8 / 语言纯度 / 停用词比 / 符号占比 / 成句率

> 已踩过的三个坑：① LSH 只找候选，**不能撞带即合并**（曾把 `dl_code` 从 139.8 万篇砍到 736 篇）
> ② 质量阈值必须**按 profile 分位数**，绝对阈值会整桶杀光 ③ 任何"账"在动完数据后都要重算

**跨 profile 重复实测：0.05%**（32,244 指纹 / 15 个共享）→ 不值得做全量去重。

---

## 九、备份（2026-11-04）

| 位置 | 内容 | 大小 |
|---|---|---:|
| 本机 `D:\backups` | 掩码 + 配额/权重/审计 json | 24.5 MB（241 掩码 + 3 json，已校验）|
| **051** | corpus-v20/v21 + val + SFT + 印尼语料 + tokenizer + 配额 | **88 GB**（逐字节核对一致）|
| 百度网盘 | 全量 | 由 worker Agent 执行 |

**002 → 051 实测 24.5 MB/s**（同集群内网，比走本机中转快 100 倍）。
大文件迁移一律走「实例间直拉」。

---

## 十、目录结构

```
config-1_5b.yaml            唯一结构来源（model: 段）
research/pretrain500.py   GPT500 / Muon / wrap_cached
research/posttrain.py     旧栈 SFT/CPT/DPO
research/sft_modern.py    新栈（GPT500 格式）SFT —— 训 arm 用这个
ops/train/_train_1b_v2.py 主训练器（DDP + WSD + 断点续训 + 吞吐优化）
ops/train/_watchdog.sh    看门狗（日志不动 → 重启续训）
ops/corpus/               语料加工：清洗 / 去重 / 配额 / 打分 / ingest
ops/sft/                  SFT 数据构建：抽取式 QA / 清洗 / 去重 / 合并
ops/eval/                 bench300 / code_eval40 / 评测集污染检查
ops/chat/webchat.py       小模型对话页（8765）
ops/serve/openai_server.py 把本地 ckpt 暴露成 OpenAI 兼容 API（11434），供中台接入
tests/test_config_1b.py   一致性测试（7 条，全绿）
docs/                     结论页；docs/bench/ 是评测集
```

---

## 十一、复现命令

```bash
# 一致性：config / 训练器 / 实算参数量 三方对齐（7 条）
python -m pytest tests/test_config_1b.py -q

# 冒烟（双卡 · 验证 compile+DDP / 显存 / 吞吐，200 步约 5 分钟；2026-11-05 已通过）
TRAIN_COMPILE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py --smoke 200 --micro 3 --seq 4096

# 正式训练（双卡 + 全部优化 · 45B · 21.9 天 ≈¥5,772（推算，待稳态实测））
# ⚠️ WSD 分叉：跑主训练时 `--steps 1831054` 必须给全，不能在 1,702,880 处提前衰减
TRAIN_COMPILE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PREFETCH_DEPTH=8 \
NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 \
torchrun --nproc_per_node=2 ops/train/_train_1b_v2.py \
  --tokens 45000000000 --micro 3 --seq 4096 --steps 1831054 --out /root/autodl-tmp/ckpt_15b

# 语料配额（v14）与盘点
python ops/corpus/_rebalance_quota.py                     # 按实扫可用量配平
python ops/corpus/_score_corpus.py --profiles <profile>   # 质量打分

# SFT 合并（含 bench_logic 防污染拦截）
python ops/sft/_merge_pair_v8.py --max-cot 150000

# arm SFT（500M 新栈）
python research/sft_modern.py --init <base.pt> --sft pair_v8.json --out arm.pt \
  --steps 12000 --batch 8 --seq 512 --lr 6e-6 --arch auto

# 评测集污染检查（倒排索引，秒级）
python ops/eval/_check_eval_contamination.py
```

---

## 十二、结论页索引

| 文档 | 内容 |
|---|---|
| **`docs/事实基线与口径.md`** | **唯一事实源（架构 / 训练 / 实测 / 配额 v14 / 判分）** |
| **`docs/PAPER.md`** | **技术报告（架构/吞吐/数据/实验/失败模式/局限性）** |
| `docs/文档对齐报告-20261105.md` | 本轮文档口径统一的逐处改动与「合法保留」清单 |
| `docs/PLAN-30B-FINAL.md` | **历史**：30B / 1.22B 定稿方案（已过时，仅在本文看历史） |
| `docs/训练吞吐优化.md` | +44% 的四处改动与实测（1.22B 架构下的历史读数） |
| `docs/多层次去重与质量排名-设计.md` | 四层去重 + 六维打分设计 |
| `docs/配比表_v14.xlsx` | 配比 / 变更历史 / 架构对比 / 评测结果 / 决策依据 |
| `docs/002架构口径核实.md` | **历史**：回应「三套参数并存」的核实结论（1.2207B 时代） |
| `docs/接入中台-本地arm模型.md` | 本地 ckpt → OpenAI 兼容 API（含四个坑）|
| `docs/印尼会计税务语料现状.md` | 印尼法规/SAK/PMK 的来源与缺口 |
| `docs/OSS版与1.17B准备.md` | OSS 专用版边界与 1B 准备清单 |
| `docs/STATUS-20261104-上午.md` | 当日完整状态（历史快照） |

---

## 十三、当前状态与待办

**已完成**：1.5B 架构锁死（1,513,627,776）与三方对齐 · 预算 45B / micro3 / seq4096（步数 1,831,054）·
双卡冒烟通过（compile+DDP 可用、显存 67.7 GB/卡）· 语料配额 v14（19 桶 100%）·
SFT 388,151 条 · 判分换 DeepSeek 裁判（撤回 13.0/100）· 备份三线 · 一致性测试 7/7

**待办**：
1. `ultrafine_zh` / `std_gov` / `annual_report` / `philosophy_zh` 的数据补齐（新增源已 +15.5B，只需 2.5B）
2. 10 个无归属 profile 建掩码（含 `guten_books` 1.61B）
3. 多层次去重 + 质量排名落地（设计已完成）
4. 45B 稳态实测吞吐（当前 17,229 tok/s 仍在爬坡，现值的 21.9 天/¥5,772 是推算）
5. **45B 开训** + WSD 分叉（跑到 93% ≈ 1,702,880 步 → kill → stable；`--steps 1831054` 必须给全）
