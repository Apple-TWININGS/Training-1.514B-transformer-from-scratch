# Laniakea-1.5B

**在 2 × A800 上从零训练的 1.51B 参数 decoder-only 语言模型：45.8B token、中文优先、自训 65k tokenizer、尺子经审计的评测体系。**

![Params](https://img.shields.io/badge/Params-1.51B-blue)
![Tokens](https://img.shields.io/badge/Pretraining-45.8B_tokens-blue)
![Context](https://img.shields.io/badge/Context-4096-9cf)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research_Preview-orange)

[Hugging Face 权重](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [SFT-Soup 发布](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch) · [English README](README.md) · [技术报告（PDF）](paper/paper.pdf) · [最新 SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) · [模型卡](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)

Laniakea-1.5B 是一个关于「小模型从零训练到底能走多远」的研究项目：自训 tokenizer、45.8B token 预训练、逐桶审计的数据管线，以及一套在相信分数之前先检查尺子的评测体系。它不是对 Qwen、Llama 或任何外部基座的包装，权重从随机初始化开始训练。

> **状态：** 研究预览版。Hugging Face 上现已发布两个 checkpoint。**SFT-10.2 final** 是主基线：[`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)；**[SFT-Soup](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)** 是额外的通用版本，由 SFT-10.2 final（0.40）与五个专家（各 0.12）权重合并得到。权重采用 `Qwen3ForCausalLM` 布局，但仓库使用自定义 `model_type: laniakea` 封装，加载时需要 `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`。其他实验臂仍是训练机上的自定义 PyTorch checkpoint。

多数内部研究臂（V21–V46：MLP-only 专家、LoRA-attention 臂、全参 SFT 专家、V37/V38 权重合并、V41/V44a 专家与 V45/V46 MoE）位于训练机、未再分发；唯一例外是权重合并的 `v38_soup_v28_replace`，已作为 **SFT-Soup** 发布。完整实验流水已移到 [内部实验臂日志](docs/bench/internal-arms-log.zh.md)；当前结果见 [610-v3 / general140_v25 报告](docs/bench/general140-balanced-v25-20261229.md)、[V37 报告](docs/bench/v37-expert-combination-20261229.md) 与 [SFT-Soup 发布报告](docs/bench/sft-soup-release-20261230.md)。

## 一览

| 项 | 值 |
|---|---|
| **参数量** | 1,513,627,776 |
| **架构** | Decoder-only Transformer：`d_model=2304`、28 层、16 个注意力头、4 个 KV 头（GQA）、SwiGLU 5120、RoPE、QK-norm、RMSNorm、tied embedding |
| **上下文** | 4,096 token |
| **Tokenizer** | 自训 BPE，65,536 词表 |
| **预训练** | 2 × A800 80GB 上训练 45.8B token（233,078 步 × 196,608：33.33B + 12.5B 十二月续训，末尾为 fixed6 退火），约 21.6k tok/s；raw 233k 基座 |
| **知识 CPT** | V19：从 raw 233k 基座续训 +2.5B token，到 step 245,716 |
| **已发布 SFT 基线** | SFT-10.2 final：raw 233k 基座 + 307,680 行数据，6,000 个 packed step |
| **额外已发布通用模型** | **SFT-Soup-from-scratch**：0.40 × SFT-10.2 final + 0.12 × 五个专家（V31 knowledge、V31 format、V32 agent+code、V33-DPO2、V28 English）；**610-v3 351**、**610-v3en 354**、general140_v25 85/140 |
| **当前最好通用点估计** | **610-v3**（均衡 general140_v25）：**V38 soup_v28_replace 351 / 610**（V37 soup_all 350；base 333；两者 general140_v25 均 85/140），已以 **SFT-Soup-from-scratch** 公开发布；610-v3en **354** vs base 334。14 臂 610-v3 语义判中 v28_replace 在严格与 hybrid 口径仍第一；比 soup_all 高 1 题仅方向性。V21–V46 的数字都在下方 **内部实验臂一览**。 |
| **语言** | 中文优先，兼顾英文；评测和 SFT 数据中包含少量多语言材料 |
| **发布** | SFT-10.2 final 已发布到 [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)，SFT-Soup 已发布到 [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)（均为 `model.safetensors` + 自定义 `model_type: laniakea` config/tokenizer；加载需要 `trust_remote_code=True`，MIT） |

## 模型家族：该选哪个 checkpoint？

| 臂 | 适合什么 | 代表结果 |
|---|---|---|
| **SFT-10.2 final** | 已发布的主通用基线 | **610-v3 333 / 610**（v2 319；v1 规则 334；v1 hybrid-semantic 367） |
| **SFT-Soup**（发布名 `Laniakea-1.5B-SFT-Soup-from-scratch`；内部 id V38 soup_v28_replace） | 额外已发布通用模型；610 当前最好点估计（语义严格/hybrid 也第一；+1 题不稳健） | **610-v3 351**；610-v3en 354；general140_v25 85/140；v1 hybrid-semantic 380 |
| **V37 soup_all**（内部） | 此前最好；四把尺子参照 | **610-v3 350**；v2 337；hybrid 357 |
| **V5 clean** | 旧短答/合规参考 | 610-v1 330；旧语义 361 |
| **V21–V46**（内部） | 历史与当前研究臂 | 见下方汇总表 |

**SFT-10.2 final** 与 **SFT-Soup** 打包发布到 Hugging Face；其余都是训练机上的内部研究 checkpoint。不同看板版本和尺子的分数不能直接比；当前主看板是 610-v3，610-v2（难版 general140_v24）与 610-v1 保留作历史/压力对照。

## 内部实验臂一览（V21–V46，选录）

除 V38 soup_v28_replace 的合并版已作为 SFT-Soup 发布外，其余都是训练机上的内部 checkpoint；SFT-10.2 final 是已发布的基线。v1/v2/v3 是不同看板，不可直接比。细节见 [内部实验臂日志](docs/bench/internal-arms-log.zh.md)（V21–V39 归档）与 V41/V44a/V45/V46 的报告。

| 臂 | 看板 | 代表结果 |
|---|---|---|
| V21 code/tool | v1 | 610 **339**；HardBench 33/90；code 21/30 |
| V21 story | v1 | 610 **337**；creative 14/30；30 题探针均值 268 字 |
| V22 MoE | v1 | 610 **341**；HardBench 27/90；不是专家能力叠加 |
| V23 MLP-only / LoRA-attention / 6 专家 MoE | v2 | 610 330–340（LoRA attention 313）；无通用增益 |
| V24 / V25 / V26 / V27 / V27-2x | v2 | 610 325 / 315 / 296 / 320 / 310；V27-2x 算术 67/198 |
| V28 英语 | v2 | 610 309；英语探针 44/100；agent 33 |
| V29 Agent+代码 | v2 | 610 318；agent 43（base 48）、code 8；probes_v26 220 |
| V29 MLP 移植（诊断） | v2 | 610 **329**；probes_v26 231/600 |
| V30 MLP-only MoE | v2 | 610 308；负结果 |
| V31 知识 / 格式 / 英语 / 逻辑+数学 v2 | v2 | 313 / 316 / 309 / 303；knowledge 91/112、fmt 22/35 |
| V32 Agent+代码 | v2 | 610 319（v3 337）；code 9/25；probes_v26 220 |
| V33 SFT / DPO / DPO2 | v2 | 305 / 311 / 313；translation 28→30/37；WMT23 留出集 COMET 0.734 |
| V34 英语补丁 | v2 | 610 299；English 26；probes english 43 |
| V35 代数/几何 | v2 | 610 309；math_extra 18/198（base 27）；唯一题 3,154 → 失败 |
| V36 逻辑 RLVR | v2 | 610 281；logic 探针 21（base 33）；300 题 2.0%=base → 失败 |
| V37 soup_all / soup_core / ties5 | v2 | 337 / 326 / 321；hybrid 357 / 346 / 345；**v3 350 / 339 / 337** |
| V38 soup 搜索 | v3 | V28-add 344；V28+DPO 342；高 V32+V28 **350**（平 soup_all，general140 84）；knowfmt 345；TIES6 **general140 92**，总分 340 |
| V38 soup_v28_replace | v3 | **351**（general140_v25 85）；V28 以同样 0.12 权重替换 V34；比 soup_all 高 1 题 → 仅方向性；语义 610-v3 独立严格 252 / hybrid 历史 372（均第一）；独立历史 ties6 最高 274 |
| V38_multitask SFT | v3 | 610 **313**（general140_v25 77/140）；低于 base 333 → 负结果 |
| V39 全参专家（mt_en / math_cot / tool_code） | v3 | 317 / 324 / 335；**没有跑赢各自最佳起点**：mt_en WMT COMET 0.7192 vs V33-DPO2 0.7385；math_cot GSM 15/100 但 arith 14/198、math_extra 19/198；tool_code BFCL **66.25%** = V32、610 335 < V32 337 → 负/中性结果 |
| V41 V27-2x 风格 raw-base 专家（math / tool / mt_en_clean） | v3en | math 335，arith 65/198 但 math_extra 11/198；tool 344，BFCL 65.5%；mt_en 327，translation 46/50 为 rule 分（严格语义 36/50），WMT23 COMET **0.6771** < V33-DPO2 0.7385 → 翻译负结果 |
| V45 SoupMoE（用 SFT-Soup 原料的新 6 专家 MoE） | v3en | 610 **339**（base 334、SFT-Soup 354）；**比 base 高 5 题 = 按项目口径 MoE 成功**；好于 V30 的 308，低于更强的 soup 参照 15 题 |
| V46 Soup-anchor MoE（SFT-Soup 常驻 anchor + top-1 残差路由到五个专家） | v3en | 610 **342**（base 334、V45 339、SFT-Soup 354）；**比 base 高 8 题 = 最佳 MoE**；路由残差相对 anchor 净亏 12 题 |
| V44a story（raw base、V27-2x 量级、3750 步） | v3en | 610 319（通用让位）；**短创意题提升**：610 creative30 LLM 判官 **1.533** vs base 1.133 / SFT-Soup 1.300；v7probe 18 项 **1.667** vs base 1.444；但 **10 篇命题完整故事仍弱**（判官 overall 1.1/5，SFT 标题组 1.0、新标题组 1.2；原始 greedy 1 篇空输出）→ 相对提升，不是成熟故事写作 |
| MoE / 全参专家路由（离线） | v3 | 逐维 oracle 371、逐题 oracle 449；规则路由 342；CV 维度路由 346；嵌套 CV 置信度回退均值 **351.8**（341–360）vs 最佳单体 soup 351 → 不部署 |

- **外部参考（官方、固定小样本）**：GSM8K-100 / BFCL-100 在 `docs/bench/external_small/`；见 [GSM8K/BFCL 报告](docs/bench/external-gsm8k-bfcl-20261229.md)。Panel：GSM8K-100 base 11% / soup_all 21% / 高 V32+V28 21% / v28_replace 22%；BFCL-100 61% / 69% / 70% / 69%。
- **四把尺子（610-v2 同批答卷）**：规则 base 319 / soup_all 337；hybrid 历史语义（旧榜协议）base 341 / soup_all 357；独立历史 rubric base 233 / soup_all 254；独立严格 0/1 base 208 / soup_all 230、V32 243。**208 是严格下界，不是旧榜语义分。** 详见 [四把尺子报告](docs/bench/ruler-decomposition-20261229.md)。
- **均衡 general140_v25**：reasoning 35（算术 9、应用题 9、逻辑 9、代码 8）、knowledge 25、fmt 20、safety 20、英语 20、翻译 20；base 83/140、ties5 90、V28 87、soup_all 85。详见 [610-v3 / general140_v25 报告](docs/bench/general140-balanced-v25-20261229.md)。
- **610-v3 语义判（14 臂）**：独立严格 v28_replace 252（base 219；V32 248、knowfmt 247、soup_all 245）；独立历史 ties6_v28 274、v28_replace 271、base 243；hybrid 历史（旧榜可比）v28_replace 372、soup_all 369、knowfmt 367、高 V32+V28 366、base 353。比 soup_all 高 1 题不构成稳健优势；不做显著性宣称。详见 [610-v3 语义判报告](docs/bench/semantic-judge-610v3-20261229.md)。
- **负结果保留**：MLP-only 专家/MoE 线、V35 数学、V36 逻辑 RLVR、V38_multitask SFT、V39 全参专家重试（mt_en/math_cot/tool_code；见 [V39 报告](docs/bench/v39-fullparam-experts-20261230.md)）、离线全参专家切换；不当作通用增益。见 [MoE/路由报告](docs/bench/moe-routing-20261229.md)。

## SFT-10 谱系结果

**先看榜/尺子标记。** 上表只统计 **历史 610-v1 规则榜（`judge_v5`）**；它不是本 README 其他地方使用的 610-v3/v3en 主榜，也不是语义榜。同一个 SFT-10.2 final 权重在 610-v1 规则是 **334**、610-v3 规则 **333**、610-v3en 规则 **334**。SFT-10 和 SFT-10.1 只评过 610-v1 规则，因此没有 610-v3/v3en 或语义对应值。

| 模型 | V 臂 | 610-v1（`judge_v5`，规则） |
|---|---:|---:|
| V5 clean | **V5** | 330 |
| SFT-10 final | —（SFT-10 谱系） | 327 |
| SFT-10.1 best（step 1200） | — | 331 |
| SFT-10.2 step 1000 | — | 326 |
| **SFT-10.2 final（step 6000）** | **—（不是 V 臂）** | **334** |

**语义榜（另一把尺子，610-v1）。** 在 **610-v1 hybrid-semantic** 榜（规则通过保留，只重判规则失败题）上，**SFT-10.2 final = 367/610**（scope A 337；独立严格 0/1 235；规则 334）；**SFT-Soup**（`V38 soup_v28_replace`，0.40 × SFT-10.2 final + 五个专家各 0.12 的合并版）= **380/610**（scope A 355；独立严格 0/1 260；610-v1 规则 350）。**380 是 SFT-Soup，不是 SFT-10.2；367/380 都不是 `judge_v5` 规则分，不能和上面的 610-v3/v3en 规则分直接比较。** 技术报告摘要里的 367/380 就是这两个值。

| 610-v1 | SFT-10.2 final | SFT-Soup（V38 soup_v28_replace） |
|---|---:|---:|
| 规则（`judge_v5`） | 334 | 350 |
| hybrid-semantic | 367（scope A 337） | 380（scope A 355） |
| 独立严格 0/1 | 235 | 260 |

**V 编号。** SFT-10 / SFT-10.1 / SFT-10.2 是 **SFT-10 谱系**的重训版本，不是 V 编号臂；**SFT-10.2 final 没有 V 编号**。**V5 clean 是 V5**；V10、V11 等是更早的另一批 SFT 实验；**V21 story 等臂以 SFT-10.2 final 为起点**，这不等于 SFT-10.2 是 V21。当前 V 臂见[内部实验臂日志](docs/bench/internal-arms-log.zh.md)。

SFT-10.2 final 是 SFT-10 谱系内当时最高的 610 点估计：比 V5 clean **+4 题**。610 的配对结果是 SFT 独对 54 / V5 独对 50，exact McNemar **p = 0.769**——这是当时的新最高点估计，不是统计上稳赢，也不是全维提升。

相对 V5 clean，SFT-10.2 final 主要赢在 **agent（+7）**、**reasoning（+3）**、**translation（+2）**；主要输在 **creative（−5）**、**code（−2）**、**safety（−2）**、**knowledge（−2）**。因此两个模型的适用场景不同：

- **SFT-10.2 final**：已发布的通用基线，也是 SFT-10 谱系内偏 agent、推理和翻译的候选。
- **V5 clean**：更好的短答/合规与创作基线；creative 仍以 18/30 对 13/30 领先，也保留了旧的语义分。

快速评测子集这里不重复展开；这些 SFT-10 结果和局限都在 [技术报告](paper/paper.pdf) 与 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) 中。

## 训练

### 预训练与知识 CPT

- **预训练：** 2 × A800 80GB 上共 45.8B token（step 169,500 的 33.33B 快照 + 12.5B 十二月续训：v8h–v8i17 与 fixed6 退火尾），约 21.6k token/s，得到 raw 233k 基座。
- **V19 知识 CPT：** 从 raw 233k 基座续训 +2.5B token（到 step 245,716）：1.664B 新料（reasoning 698.8M、英文 467.8M、过滤后的中文百科 497.4M）+ 0.836B 旧 clean 核心；所有 profile 都少于 1 遍。
- **V19 SFT-2：** 两阶段 SFT（201,257 条通用数据，再 12,977 条官方格式 MCQ）是知识向的 SFT 基线。
- **CPT v3 1.5B pilot（2027-01-01）：** 最终快照 step 238,087（46.81B token）；610-v3 **313/610**（raw base 313）、610-v3en **315/610**（raw base 317）。reasoning +5、fmt +3，safety −3、English −3，knowledge 持平；没有 V19 式塌方。在其上重训 SFT-10.2：610-v3en **339/610**（比 raw base 的 334 高 5；strict 226 / historical 253），差 1 题未过 340 门禁；V21 code/tool、V42b-GSM、SFT-Soup 在 CPT base 上仍待跑。仍是基座级 pilot，不是发布模型。详见 [CPT v3 报告](docs/bench/cpt-v3-1p5b-20270101/README.md)。

### SFT-10.2 final

- **数据：** 307,680 行 / 248,182 个唯一 prompt / 52.38M token。配比：清洗后的 SFT-10 全量 223,530 行（已含一份 `e_creative` 10,194 行）+ 之前漏收的 E 安全/EQ 数据 24,652 行 ×3 + 再加一份 `e_creative`（10,194 行）= 307,680 行。清除了旧的劣质 safety/empathy 桶、名字/persona 串味，并删掉 2 条已知近似 replay 题。
- **训练：** raw 233k 初始化；6,000 个 packed step，batch 2 × 2048，lr 1e-6，warmup 100，block-diagonal attention mask，no replacement；末 loss 1.9589。
- **没有使用坏答案 SFT、纠错对 SFT 或 DPO。**
- **Checkpoint：** `<CKPT_DIR>/ckpt_sft_v102_full.pt`
- **训练数据：** `<CKPT_DIR>/sft_v20/sft10_2_full_mix_v1.jsonl`

SFT-10.1 是从 SFT-10 step 8000 做的定向修复（62,648 行、2,357 步、lr 3e-7）；step 1200 的 610 达到 331，但更广的评测表现没有恢复，因此未采用。详见 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md)。

内部研究臂（V21–V39 归档）的训练细节在 [内部实验臂日志](docs/bench/internal-arms-log.zh.md)；V41/V44a/V45/V46 见各报告。

## 计算与架构预算

### 参数精确核算

| 组成部分 | 参数量 |
|---|---:|
| Token embedding（65,536 × 2,304） | 150,994,944 |
| 每层 Q/O 投影（2 × 2,304 × 2,304） | 10,616,832 |
| 每层 K/V 投影（2 × 576 × 2,304；4 个 KV 头 × 144） | 2,654,208 |
| 每层 QK-norm（2 × 144） | 288 |
| 每层 SwiGLU gate/up/down（3 × 5,120 × 2,304） | 35,389,440 |
| 每层两个 RMSNorm gain（2 × 2,304） | 4,608 |
| **每层合计** | **48,665,376** |
| 28 个 decoder 层 | 1,362,630,528 |
| 最终 RMSNorm | 2,304 |
| tied LM head | 0（与 embedding 共享） |
| **总计** | **1,513,627,776** |

逐项相加正好等于 README 上报的参数总量，没有未解释的差额。

### Token、时间与硬件

- **Token：** 45.8B（233,078 × 196,608：33.33B + 12.5B 续训；最后约 4.9B 用 fixed6 退火）。按 20×N 经验规则，1.51B 参数对应约 30.3B；45.8B 约为其 1.5 倍，是有意的小模型 over-train，用训练算力换推理成本。
- **吞吐与推算时长：** 按 README 上报的约 21.6k token/s，45.8B token 在纯训练、该平均吞吐下约需 24.5 天；这是由吞吐推算的估算值，不是实测 wall-clock。
- **推算 MFU（估算）：** 按稠密训练常见的 ≈6N FLOPs/token 近似，21.6k token/s 对应约 196 TFLOP/s 的模型算力；按 2 × 312 TFLOP/s 的 bf16 峰值计算约为 31% 的模型 FLOPs 利用率（MFU）。这是由吞吐推算的估算值，不是日志实测指标，且忽略了 attention 等额外 FLOPs。
- **硬件与并行：** 记录中的运行是 2 × A800 80GB。仓库中的预训练入口是双进程 DDP（`torchrun --nproc_per_node=2`），使用 fused AdamW；不是 ZeRO/TP/PP 配置。README 没有记录精确的单卡峰值显存拆分。
- **显存估算：** 1.51B 参数的 bf16 权重 + 梯度约 6.1GB/卡；若 AdamW 动量以 fp32 存储，再加约 12.1GB。精确的优化器状态 dtype 和单卡实测峰值这里没有记录；运行文档为 2 × A800 80GB。
- **Checkpoint：** 预训练 checkpoint 是完整训练状态（模型 + 优化器 + step + tokens-seen）；raw 233k 状态约 16.9GB，因此 CPT 能从 step 245,716 续训。SFT checkpoint 是推理用的 model-only 文件。
- **KV cache（GQA）：** 在 4,096 token、bf16 下，4 个 KV 头的 K/V cache 约 0.25 GiB/序列，16 个 KV 头约 1.0 GiB/序列（不含分配器开销）。
- **架构选择：** QK-norm 对 q/k 做 per-head RMSNorm，是 233k 步长训练的稳定性保险；tied embedding 让输出/输入共享同一张 65,536 × 2,304 矩阵（上表只计一次）；自训 65k BPE 中文优先；没有 chat template，使用 `问：…\n答：`。

### 稳定性与数据纪律

- packed SFT 使用 block-diagonal attention mask 与 no-replacement 采样；QK-norm 开启。
- V19 CPT 所有 profile 都不超过一遍；SFT-10.2 清除了低质量 safety/empathy 桶、名字/persona 串味行和两条已知近似 replay 题。
- 负结果保留在 [内部实验臂日志](docs/bench/internal-arms-log.zh.md)：SFT-10.1 在 step 1200 达到 331/610 但未采用；MLP-only 专家/MoE 线、V35 数学、V36 逻辑 RLVR 都没有带来通用增益。
- 故障域与 NCCL 事件历史保存在归档运行日志中，这里不展开。

### MinHash 去重与 PII

- **MinHash / 近重复：** 语料工具对文档做 token 5-gram 的 MinHash（32 置换、16 band × 2 row）加 LSH 与并查集，产出每个 profile 的 `dedup_keep.npy`；归档的 v21 账本记录 **35/35 个 profile 已处理**，代码、法律等 profile 删除率很高。多个 SFT 构建器和审计也使用 MinHash/LSH 做题面/答案的近似重复检查。覆盖并不统一：部分来源（如 OpenMathReasoning 的 problem 去重）只做精确 hash，残余近重复风险按数据集审计。
- **PII / 密钥：** 文档级清洗会整篇丢弃含手机号、18 位身份证、邮箱、QQ/微信联系方式的文本；agent 日志构建器用正则脱敏 HF/API/GH/AWS/GCP/Slack token、私钥、密码、手机号、身份证和邮箱；RAG 构建器使用同一套人名/金额脱敏规则。审计后，V19 CPT 剔除了含法院文书 PII 的 CWT/法律来源。这些是正则/规则过滤，不是完整的 NER 模型：不能保证 100% 召回，部分网页/法律文本中仍有残余非正式 PII 风险。实现见 [去重工具](ops/corpus/_dedup_profile_gpu.py)、[PII 清洗器](ops/corpus/_clean_bins.py)、[agent 日志脱敏器](ops/corpus/_build_dsh_agent_logs.py) 与 v21 账本。

## 能力与局限

**擅长什么**

- **可复现的 1.5B 基线。** SFT-10.2 final 已发布到 Hugging Face；610-v3 333、610-v2 319。项目保留了数据审计、尺子检查与负结果。
- **专家组合。** V37 soup_all 在四把尺子下都超过 base（610-v3 350；v2 337；hybrid 357；严格 230 vs base 208）：合并知识、格式、Agent+代码、翻译、英语五类专家。后续一个用 V28 以同样 0.12 权重替换 V34 的权重 soup（**V38 soup_v28_replace**）在 610-v3 规则下 **351/610**、general140_v25 85/140，比 soup_all 高 1 题，是当前点估计最好的候选；差异仅方向性；14 臂 610-v3 语义判中它仍在严格与 hybrid 口径第一，但对 soup_all 没有稳健优势。
- **窄专项确实有增益。** V31 知识 91/112、V31 格式 22/35、V32 code 9/25、V33 翻译 30/37（WMT23 留出集 COMET 0.734 vs base 0.558）、V28 英语探针 44/100，这些都是 slice 增益，不是通用胜利。
- **评测纪律。** 规则 / hybrid 历史 / 独立历史 rubric / 独立严格 0/1 四套尺子并列；610-v1/v2/v3 分开；负结果保留。

**还不擅长什么**

- **推理与算术。** 均衡 general140_v25 上 base 只有 83/140：reasoning 11/35（算术 3/9、应用题 1/9、逻辑 5/9、代码 2/8）、fmt 11/20。V35 代数/几何因模板重复失败，V36 逻辑 RLVR 因组内零方差停滞。不要把这里的任何 1.5B 臂当作强推理模型。
- **格式/指令遵循。** general140_v25 的 fmt 是 11/20；V31 格式臂只提高到 13/20。
- **专项之间的取舍。** soup_all 的 agent 从 48 掉到 42，英语也不如 base；V28 在 general140_v25 有 87 但 610-v3 只有 322。没有单臂在所有维度都赢。
- **全参专家切换。** 610-v3 离线逐维 oracle 371、逐题 oracle 449，而最佳 soup 是 351；但 TF-IDF 任务路由器（维度准确率 95.6%）只有 346，嵌套 CV 置信度回退均值 351.8（341–360），相对单模型没有稳定净收益。因此未实现切换；要有可部署路由器，需要每维领先幅度大得多。详见 [MoE/路由报告](docs/bench/moe-routing-20261229.md)。
- **长篇故事、代码执行与产品安全。** 仍然弱；没有红队。研究预览版不是安全评审发布版；服务路径的确定性危机闸门是安全网，不是完整策略。
- **统计强度。** 610 卷的题目抽样区间约 ±19.5 题；140 题子集 ±3–5 题只作方向。这里不做新的显著性宣称；不同看板版本/尺子的分数不可互换。

## 评测

- **610-v3（主榜，2026-12-29）。** 610-core 470 + 均衡 general140_v25 140；确定性 `judge_v5`（规则）判分。base SFT-10.2 333；V37 soup_all 350；V38 soup_v28_replace 351（general140_v25 85）。14 臂语义判：独立严格 v28_replace 252（base 219），hybrid 历史 372（base 353）；独立历史由 ties6_v28 274 领先（v28_replace 271）。610-v2 用更难的 general140_v24（base 319；soup_all 337），保留作 hard-stress 对照；610-v1 是旧榜（base 334）。版本之间不可比。
- **610-v1 语义榜。** 在 610-v1 hybrid-semantic 榜（规则通过保留，只重判规则失败题）上，SFT-10.2 final **367/610**（scope A 337；独立严格 0/1 235；规则 334），SFT-Soup **380/610**（scope A 355；独立严格 0/1 260；610-v1 规则 350）。380 是 SFT-Soup，不是 SFT-10.2；这两个语义分与 SFT-10 谱系表的 `judge_v5` 规则分不是同一把尺子。
- **四把尺子。** 规则 v5/v6；hybrid 历史语义（旧榜协议）；独立历史 rubric 全题重判；独立严格 0/1。以 610-v2 同批答卷为例：base 319 / 341 / 233 / 208；soup_all 337 / 357 / 254 / 230；V32 严格 243。208 是严格下界，不是旧语义分；judge 版本不可互换。610-v3（14 臂）对应 hybrid 历史 / 独立严格：base 353 / 219、v28_replace 372 / 252。
- **专项评测。** probes_v26（600）、expert suite（76）、WMT23 留出集 + COMET-22、math_extra、logic 300、HardBench 仍用于专项结论；翻译应看 COMET/WMT23，不能只看 610 的关键词 translation 维。
- **噪声。** 重测 κ = 0.990（608/610 一致）；题目抽样 95% 区间 ±19.5 题；140 题子集约 ±3–5 题。不做新的显著性宣称。
## 使用

### Hugging Face（SFT-10.2 final）

SFT-10.2 final 权重可作为 Transformers checkpoint 加载：[`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)。权重采用 `Qwen3ForCausalLM` 布局，仓库内提供 `LaniakeaConfig`/`LaniakeaForCausalLM`（`model_type: laniakea`）封装，加载时需传 `trust_remote_code=True`；与源 checkpoint 的 logits 一致性为余弦 0.999833、最大绝对差 0.2923。

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "WILL-GSL/Laniakea-1.5B-from-scratch"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

prompt = "问：中国的首都是哪里？\n答："
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(
        **inputs, max_new_tokens=64, do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
print(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

使用 `问：…\n答：` 补全格式；没有随附 chat template。

### Hugging Face（SFT-Soup-from-scratch）

额外通用版本见 [`WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)：它由 SFT-10.2 final（0.40）与五个专家（各 0.12）线性权重合并，**没有再做额外训练**。**610-v3en 354/610**（base 334）、**BFCL-400 61.25%**（base 56.25%）；将上面代码的 `repo_id` 换成它即可加载。它是通用补全模型，不是 chat 微调助手；610 agent 规则分低于 base（43 vs 48），尽管 BFCL 提升。从零训练/SFT 经验、评测细节与局限见 [SFT-Soup 发布报告](docs/bench/sft-soup-release-20261230.md) 与 [Hub 模型卡](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)。

### 自定义 PyTorch checkpoint（其余臂）

其余臂是训练机 `<CKPT_DIR>` 下的内部 checkpoint，未再分发。V37 soup 与 V31–V34 专项臂使用自定义 `.pt` 格式（`model` state_dict + `meta`），由本仓库的 runner 加载；归档的 V22/V23 MoE 实验使用单独的 safetensors 目录。详见 [V37 报告](docs/bench/v37-expert-combination-20261229.md) 与 [内部实验臂日志](docs/bench/internal-arms-log.zh.md)。

```bash
# 仓库冒烟测试
python -m pytest -q
```

历史内部臂的训练命令、checkpoint 路径和评测日志见 [内部实验臂日志](docs/bench/internal-arms-log.zh.md) 与 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md)；当前工作见 [610-v3/general140_v25 报告](docs/bench/general140-balanced-v25-20261229.md) 与 [V37 报告](docs/bench/v37-expert-combination-20261229.md)。checkpoint 和日志仍在训练机上。

## 文档

- [技术报告 — PDF](paper/paper.pdf) · [LaTeX 源](paper/paper.tex)
- [610-v3 / general140_v25 报告](docs/bench/general140-balanced-v25-20261229.md) · [V37 专家组合](docs/bench/v37-expert-combination-20261229.md) · [四把尺子](docs/bench/ruler-decomposition-20261229.md) · [语义判](docs/bench/semantic-judge-20261229.md)
- [610-v2 榜](docs/bench/board610-v2-20261228.md) · [V35/V36 数学逻辑](docs/bench/v35-v36-math-logic-20261229.md) · [V33/V34 英语](docs/bench/v33-v34-english-20261229.md) · [judge_v6 审计](docs/bench/judge-v6-audit-20261229.md)
- [内部实验臂日志（V21–V39 归档）](docs/bench/internal-arms-log.zh.md) · [SFT-10.1/10.2 审计](docs/audit/sft10-1-sft10-2-20261225.md)
- [V5 clean 榜](docs/bench/board610_v5clean_20261217.md) · [Pilot-50](docs/bench/smallmodel-pilot-v1/README.md)
- [SFT-Soup 发布报告](docs/bench/sft-soup-release-20261230.md) · [V41 专家报告](docs/bench/v41-v27style-experts-20261230.md) · [判据审计](docs/bench/judge-audit-20261230.md)
- [6 模型 610 小榜（v3en，迭代中）](docs/bench/small-board-610v3en-20261230.md) · [V42-GSM 报告](docs/bench/v42-gsm-specialist-20261230.md)
- [V43 六专家融合（IF6 负结果）](docs/bench/v43-fusion-six-20261230.md)
- [10 臂语义 / 语感 / 事实错误评审（v3en）](docs/bench/semantic-language-fact-610v3en-20261230.md)
- [模型卡（SFT-10.2 final）](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [模型卡（SFT-Soup）](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch) · [部署说明](docs/deploy/k8s.md)

## 仓库结构

```text
ops/train/      预训练与 SFT 训练器、采样器和数据管线
ops/eval/       610 / HardBench / 代码执行评测
ops/bench/      榜单构建、判分器与测试
ops/serve/      OpenAI 兼容适配器和本地聊天页
models/         GPT-500 / 1.5B modern decoder、分页注意力
research/       预训练实验
paper/          paper.tex 与编译后的 PDF
docs/           审计、榜单、模型卡和操作手册
```

## 许可证与致谢

见 [LICENSE](LICENSE)。模型权重和数据产物由本仓库生成；第三方评测模型保留各自许可证。

这是一个人机协作项目：夜神月GSK 定方向与评测标准；DeepSeek Agent 负责训练、评测、数据审计和工程实现。双方共同遵守一条规则：先验证再训练；先对尺子，再信分数。

## 路线图 / 发布清单

- [x] Hugging Face 发布 SFT-10.2 final。
- [x] 额外发布 **SFT-Soup-from-scratch**（`v38_soup_v28_replace`，当前最好通用点估计；[发布报告](docs/bench/sft-soup-release-20261230.md)）。
- [x] 内部研究臂 V21–V46 与均衡 610-v3 评测。
- [x] V38 权重搜索 soup（最佳：soup_v28_replace 351）与全参专家切换的离线路由基线（未超过最佳 soup；不部署 MoE 切换）。
- [ ] V38 SFT 臂：格式/指令与均衡通用刷新（见内部队列）。
- [ ] V35 数学数据重建（唯一题、可验证答案）与 V36 逻辑 RLVR 重试，先在数据/方差审计通过后启动。
- [ ] GGUF / 4-bit 量化；公开评测 runner；红队与策略文档；每卡显存/吞吐报告。
- [ ] 打包内部 checkpoint（不在 Hugging Face）。
