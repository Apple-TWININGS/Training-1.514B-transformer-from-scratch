# Laniakea-1.5B

**在 2 × A800 上从零训练的 1.51B 参数 decoder-only 语言模型：45.8B token、中文优先、自训 65k tokenizer、尺子经审计的评测体系。**

![Params](https://img.shields.io/badge/Params-1.51B-blue)
![Tokens](https://img.shields.io/badge/Pretraining-45.8B_tokens-blue)
![Context](https://img.shields.io/badge/Context-4096-9cf)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research_Preview-orange)

[Hugging Face 权重](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [English README](README.md) · [技术报告（PDF）](paper/paper.pdf) · [最新 SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) · [模型卡](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)

Laniakea-1.5B 是一个关于「小模型从零训练到底能走多远」的研究项目：自训 tokenizer、45.8B token 预训练、逐桶审计的数据管线，以及一套在相信分数之前先检查尺子的评测体系。它不是对 Qwen、Llama 或任何外部基座的包装，权重从随机初始化开始训练。

> **状态：** 研究预览版。**SFT-10.2 final** 已发布到 Hugging Face：[`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) —— 原生 `Qwen3ForCausalLM` 兼容 safetensors，可直接用 `AutoModelForCausalLM` 加载，无需 `trust_remote_code`。项目里另有多个面向不同目标的实验臂（自定义 PyTorch checkpoint，位于训练机、未再分发）；按任务选择版本。

V21 code/tool、V21 story、V22 MoE 原型、V23 MLP-only 专家、V23 6 专家 MoE、V23 竖式补课臂、V23b 推理复训、V23c LoRA attention 臂、V24/V25/V27/V27-2x/V28/V29 from-base 全参 SFT 臂、V26 from-base LoRA、V29 MLP 移植诊断、V30 6 专家 MLP-only MoE 与 V31/V32 全参新臂都是内部研究臂，不属于 Hugging Face 发布内容。详见 [V21 专项臂](docs/bench/v21-expert-arms-20261227.md)、[V22 MoE Phase 1](docs/bench/moe-v22-phase1-20261227.md)、[V23 专家](docs/bench/v23-expert-arms-20261227.md)、[V23 6 专家 MoE](docs/bench/moe-v23-6expert-20261227.md)、[V23 竖式补课](docs/bench/v23-vertical-lesson-20261227.md)、[V23b 推理复训](docs/bench/v23b-reasoning-retrain-20261228.md)、[V23c LoRA attention](docs/bench/v23c-lora-attn-probes-20261228.md)、[V24 from-base SFT](docs/bench/v24-frombase-sft-20261228.md)、[V25 from-base SFT](docs/bench/v25-frombase-sft-20261228.md)、[V26–V28 专家与小卷](docs/bench/v26-v28-experts-and-probes-20261228.md)、[V29 Agent/代码专家 + Agent 探针 + MLP 移植](docs/bench/v29-agent-code-20261228.md)、[V30 MLP-only MoE](docs/bench/v30-moe-20261228.md)、[V31/V32 新臂](docs/bench/v31-v32-new-arms-20261228.md)、[610-v2 报告](docs/bench/board610-v2-20261228.md) 以及数据审计（[混合集](docs/bench/data-audit-mixes-20261228.md)、[SFT 配方](docs/bench/data-audit-sft-20261228.md)、[logic/小卷](docs/bench/data-audit-logic-20261228.md)、[V31](docs/bench/v31-data-audit-20261228.md)）。

## 一览

| 项 | 值 |
|---|---|
| **参数量** | 1,513,627,776 |
| **架构** | Decoder-only Transformer：`d_model=2304`、28 层、16 个注意力头、4 个 KV 头（GQA）、SwiGLU 5120、RoPE、QK-norm、RMSNorm、tied embedding |
| **上下文** | 4,096 token |
| **Tokenizer** | 自训 BPE，65,536 词表 |
| **预训练** | 2 × A800 80GB 上训练 45.8B token（41.5B 主训练 + 4.3B 退火），约 21.6k tok/s；raw 233k 基座 |
| **知识 CPT** | V19：从 raw 233k 基座续训 +2.5B token，到 step 245,716 |
| **最新已发布 SFT** | SFT-10.2 final：raw 233k 基座 + 307,680 行数据，6,000 个 packed step |
| **最新内部结果** | **MLP-only V29 on SFT-10.2（诊断臂）610-v2 329/610**（agent 50、code 7、reasoning 40）/ probes_v26 **231/600**；V24 from-base SFT 610-v2 325（base 319）/ 算术 35 / GSM 34；V21 code/tool 323；V27 320 / 算术 36；**V27-2x（数据翻倍 + replay 28%）算术 holdout 67/198（33.8%）**；V28 309 / 英语小卷 44/100；V29 Agent/代码全参 **318**（agent 43 vs base 48、code 8、probes_v26 220、Agent 探针 22/61 vs base 24）；V26 LoRA 296；V23c 算术 40/198；v26 六套小卷基线 191–220/600（base 219、V21 story 220）；**V30 6 专家 MLP-only MoE 610-v2 308（base 319；GSM 20/300；router 偏向 V25，同族共选 lift 3–6×；MLP 快筛 V28 317 / V24 318 / V5 clean 307）**；**V31 百科事实臂 313/610，knowledge 91/112 新高（base 83、此前最高 89），probes_v26 216，无印尼语 312/604**；**V31 英语翻译臂 309（翻译 29/37 并列最高、无印尼语 28/31；english 22、probes english 38）；V31 逻辑+数学 v1 失败（306；probes logic 16）**；**V32 Agent+代码 v2 319（code 9/25 新高、agent 45、probes codetool 42 新高、HardBench 26/90、agent 探针 22/61）——比 V29 全面更强，但 Agent 仍低于 base**；**V31 格式指令臂 316（fmt 22/35 新高、eq 18/18、probes english 44 追平最高、safety 51；agent 34）**；**V31 逻辑+数学 v2 303（reasoning 37=base、arith 56/198；logic 探针 22、math_extra 20/198）**；**V30 router 的 top-1 推理消融 313/610（top-2 308，+5；reasoning 32→36、creative 11→14、knowledge 83→85；arith 28；agent 探针 19/61；科目卷 25/76）——仍低于 base 319 与 V29-MLP 329，MLP-only MoE 不可行结论不变**；**V33 英语翻译臂（TowerBlocks-MT 中英平行 + WMT 多领域 7:3，1600 步）305 → DPO（自生成 6 候选 + COMET-22 top/bottom，738 对，150 步）311 → in-domain DPO2（120 步）313；610 translation 28→29→30/37（无印尼语 29/31，首次超过 V31 的 29）；WMT23 干净留出集（200 句，未参与训练）COMET：base 0.558 → V31 0.686 → V33 0.716 → DPO 0.734，chrF/BLEU 同向——610 的 37 题关键词判分严重低估真实翻译提升；agent 32（base 48）→ 只作翻译腿**；**V34 英语补丁独立小臂（回译 613 条 95% 真配对+5% 随机配对，COMET 回环+chrF 过滤；通用英语 11,302 条；45 万 token≈V33 的 1/3、450 步）299，610 english 26（V31 22、base 24；追平 V28 最高）、probes english 43；translation 23**；**V35 代数/几何臂（Chinese Reasoning v1；审计：10,140 行只有 3,154 个唯一题，几何 176、概率 98、逻辑 4）309，math_extra 18/198（base 27）、arith 22、Chinese holdout 17/402 唯一题（4.2%）→ 失败**；**judge_v6 审计（保留 v5；修 translation 关键词 + tool 日期/数字参数；37 臂重打）：base 314、V29-MLP 326、V33-DPO2 313、V35 307、V36 275、V37 soup_all 333（新最高）、soup_core 325、ties5 323；translation 下降（base 28→21、V31 29→27、V33 28→27、DPO 29→28、DPO2 30→29），agent +1–3；610 translation 的 COMET-22：base 0.736、V31 0.849、V33 0.862、DPO 0.863、DPO2 0.871**；**V36 逻辑 RLVR（SynLogic+Enigmata GRPO；150 步）281（base 319）、probes 192（logic 21 vs base 33），训练停滞（used 7/8→0–1/8；reward 0.222→0.409→~0.30）→ 负结果**；**四把尺子（2026-12-29，同一批 610-v2 答卷）：规则 v5/v6：base 319/314、soup_all 337/333；hybrid 历史语义（旧榜协议）：base 341、soup_all 357、V29-MLP 352、soup_core 346、ties5 345、V32 340、V34 325、V35 330、V36 300；独立历史 rubric 全题重判：base 233、V32/ties5 262、soup_all 254、V36 222；独立严格 0/1 全题重判（下界）：base 208、V32 243、soup_all 230、V36 205。610-v2 相对 v1 把 140 道 domain 知识题（base 84/140）换成 140 道 general140（base 69/140；65 推理 / 25 常识 / 20 格式 / 15 安全 / 8 英语 / 7 翻译），正好解释 base 334→319；208 不是旧榜语义分。V32 的 +35 只在独立严格口径成立（hybrid 340≈base 341）；soup_all 在四把尺子下都高于 base，规则/hybrid 下最高；V36 在所有语义口径都低于 base。V37 权重合并：soup_all 337/333 规则、357 hybrid、254 独立历史、230 独立严格；soup_core 326/325/346/250/226；ties5 321/323/345/262/227；切换 oracle 规则 367 / 严格独立 280（6 专家 358/267）；先权重合并+切换，LoRA-attention 专家非首选**（研究臂，未发布） |
| **语言** | 中文优先，兼顾英文；评测和 SFT 数据中包含少量多语言材料 |
| **发布** | SFT-10.2 final 已发布到 [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)（`model.safetensors` + Qwen3 兼容 config/tokenizer，MIT）；其余臂为训练机上的内部 checkpoint（未再分发；V21/V22 仅内部使用） |

## 模型家族：该选哪个 checkpoint？

| 臂 | 适合什么 | 代表结果 |
|---|---|---|
| **V22 MoE**（内部） | 研究原型：4 个同基座专家 + top-2 路由 | 610 规则 **341**；HardBench v1 27/90；故事探针 creative 182 字；**还不是专家能力叠加** |
| **V21 code/tool**（内部） | 代码/工具调用专项 | 610 规则 **339**；HardBench v1 **33/90**；code **21/30**；tool arith **26/30**、table **10/10** |
| **V21 story**（内部） | 短/中篇故事专项；当前故事候选 | 610 规则 **337**；creative **14/30**；30 题 creative 探针均值 268 字；长篇仍弱 |
| **SFT-10.2 final** | 已发布的通用基线；综合 agent / reasoning 侧 | **610 规则：334 / 610（54.8%）**；Hugging Face 发布 |
| **V5 clean** | 短答/合规参考；旧语义分以及 creative/code 基线 | 610 规则 **330** / 旧语义 **361**；pilot-50 **24/50** |
| **V19 SFT-2** | 知识 CPT 后的 SFT 基线 | 610 规则：**311 / 610** |
| **V11 HardBench** | 较早的代码/工具臂 | HardBench v1 **37/90**；610 规则 317 / 旧语义 348 |
| **V7d** | 较早的故事臂 | 故事 judge **1.20/5**；已被 V21 story 取代 |

这些臂的训练目标不同，不能拼成同一个榜单。**尤其注意：V5 clean 的旧语义 361 与上表规则分使用的是不同尺子，不能直接相减；每一对规则/语义数字同理。** V21/V22 是内部研究 checkpoint；目前只有 **SFT-10.2 final** 打包发布到 Hugging Face，其余臂是训练机上的自定义 PyTorch checkpoint（`model` state_dict + `meta`）或 V22 的 Qwen3-MoE 目录，均未再分发。

## V21 专项臂与 V22 MoE（内部）

后 SFT-10 阶段从单一通用 SFT 臂转向领域专项臂，并做了第一版 MoE 原型。它们都使用同一个 raw 233k 基座，均未发布到 Hugging Face。

| 臂 | 610 规则 | 专项评测 |
|---|---:|---|
| **V22 MoE** | **341** | HardBench v1 27/90；故事探针 creative 182 字 |
| **V21 code/tool** | 339 | HardBench v1 **33/90**；HardBench-code **21/30**；tool arith **26/30**、table **10/10** |
| **V21 story** | 337 | creative 14/30；30 题 creative 探针均值 268 字 |
| SFT-10.2 final（已发布） | 334 | 通用基线 |
| V5 clean | 330 | creative 18/30 |

- **V21 code/tool** 是当前代码/工具专家：610 339、HardBench 33/90。相对 V20 code/tool，HardBench +14 题、code +19 题、tool arith +26 题；相对 V11，用 4 道 HardBench 换来了更高的 610（339 vs 317）、code（21/30 vs 8/30）和 tool arith（26/30 vs 22/30）。
- **V21 story** 改善了短/中篇故事：30 题 creative 均值从 SFT-10.2 的 143 字升到 268 字，creative 14/30。长篇仍弱（raw 长探针 583/259/496 字；Q&A 198/675/756 字），且 10 条 creative 里有 3 条不足 120 字。
- **V22 MoE** 是 4 专家同基座原型：共享 SFT-10.2 的 attention/embedding/norm；专家 MLP 来自 SFT-10.2、V5 clean、V21 code/tool 和 V21 story；top-2 路由；总参数 4.49B（每 token 激活 2 个专家）。初始 router 610 = 335，gate 训练 3,000 步后 = **341**。但它仍丢失专项能力：HardBench 27/90（V21 code/tool 33），故事 creative 182 字（V21 story 268）。top-1 推理诊断也没有帮助（HardBench 27/90；creative 156 字）。**它是一个略强的通用混合体，不是专家能力叠加。** router 训练让 code/tool 更偏向专家 2、story 更偏向专家 3，但专家 3 也被大量用于 general，专家 1（V5 clean）始终偏弱。详见 [V21 专项臂](docs/bench/v21-expert-arms-20261227.md) · [V21 故事样例](docs/bench/v21-story-examples-20261227.md) · [V22 MoE Phase 1](docs/bench/moe-v22-phase1-20261227.md)。

### V23 MLP-only 专家与 6 专家 MoE（内部，负结果）

- 从 SFT-10.2 出发训练两个 MLP-only 专家（attention/embedding/norm 冻结；990,904,320 / 1,513,627,776 参数可训练，84 个张量）：推理/算术（3000 步）与英语/翻译（2000 步），lr 4e-7。MLP 权重相对 L2 只变了 0.14%/0.16%，attention/embedding 变化为 0。610 **332 / 330**，HardBench v1 28/90 和 27/90，科目卷 24/76 和 25/76（基座 25/76）：没有出现专项能力。修正算术 holdout 判分器（原先把复述的输入数当成答案）后，推理专家 25/198、基座 27/198；见 [V23 专家报告](docs/bench/v23-expert-arms-20261227.md) 与 [V23 竖式补课报告](docs/bench/v23-vertical-lesson-20261227.md)。数据配比、质量门与对不可靠 Qwen-7B 教师分的审计见专家报告。
- 6 专家 MoE（V22 的 4 个专家 + 两个 V23 MLP-only 专家），随机 gate `N(0,0.02)`、`aux=0.02`、top-2、6000 步 router-only 训练：**610 335**（V22 341；在尺子噪声内），无死专家，负载接近均匀（固定样本 top-k 份额 e0–e5 = 0.178/0.133/0.122/0.254/0.155/0.158），有中等领域路由（code/tool→e2、story/creative→e3、reasoning→e4、English→e5）。1000 步低 lr 部分解冻联合微调（全部 attention + 最后 2 层 + router，0.797B 可训练）后 **610 339**（+4，噪声内）；HardBench/科目卷不变；修正提取器后 GSM8K-CN 21→18/300、算术 holdout 仍为 25/198。详见 [V23 6 专家 MoE 报告](docs/bench/moe-v23-6expert-20261227.md)。
- 竖式补课臂：从推理专家继续训练，数据 `scratch_vertical`（9,783 行、8 种运算、逐位进位/借位模板）+ 30% SFT-10.2 replay，MLP-only、lr 2e-6、1500 步。MLP 权重相对 L2 变化 0.343%，attention/embedding 仍冻结。它在训练覆盖范围内学会了竖式模板——算术 holdout 加法 **7/33**（补课前 1/33、基座 0/33）——但整体 610 **336**（+4，噪声）、算术 holdout **21/198**（补课前 ban=0 为 28/198）、HardBench 23/90（28）、GSM8K-CN 27/300（23）、科目卷 25/76（24）。4 位减法、2×3 乘法、4–5 位除法、混合多步与应用题不在训练覆盖内，所以只迁移了加法。详见 [V23 竖式补课报告](docs/bench/v23-vertical-lesson-20261227.md)。
- **V23b 推理复训（MLP-only、lr 2e-6、1500 步）** 检验两个假设：A 臂（原推理混合集）610 **339**、算术 holdout 30/198、HardBench 26/90、GSM8K-CN 19/300、科目卷 24/76；B 臂（另加新生成的 `scratch_vertical_v2` 桶——6,375 行，覆盖 4 位加减、2×3/3×3 乘、4–5 位带余除法、混合多步与应用题——占域内 22%、总 tokens 15.4%）610 **340**、算术 holdout 30/198、HardBench 26/90、**GSM8K-CN 30/300**、科目卷 26/76。MLP 相对 L2 为 0.264%/0.289%，attention/embedding 仍冻结。只提高 lr 没有拉起算术；扩大覆盖并混入只对应用题类略有益，多位数算术仍未提升。详见 [V23b 报告](docs/bench/v23b-reasoning-retrain-20261228.md)。
- **V23c（SFT-10.2 起、MLP + LoRA attention）**：28 层 attention 的 q/k/v/o 挂 rank-8 LoRA（alpha 16、lr 1e-4）+ MLP 全训（lr 2e-6），V23b 混合集 1500 步；可训练 994,258,944（MLP 990,904,320 + LoRA 3,354,624），23 分 42 秒，末 loss 1.2647。MLP 相对 L2 0.242%；**112 个 attention 张量变化**（embedding/norm 未变）。算术 holdout **40/198（20.2%）**——本线最好（base 27、V23b B 30、V23 推理 28）——但 610-v2 **313** vs base 319 / B 317 / V23 推理 314、HardBench 26/90（arith 7/30）、GSM8K-CN 27/300、科目卷 24/76：算术有信号，通用没有增益，reasoning/translation/english 有小幅交换。详见 [V23c 报告](docs/bench/v23c-lora-attn-probes-20261228.md)。
- **610-v2** 用 140 道全新通用能力题替换原 140 道专业 `domain` 题（`docs/bench/general140_v24.jsonl`：算术 30、逻辑 20、代码阅读 15、指令/格式 20、英语 8、翻译 7、安全 15、常识 25；610 = 610-core 470 + general140）。参考答案 140/140 通过 `judge_v5`，空/假答案通过 0，与训练/评测集零重合。610-v2：V24 from-base **325**、base **319**、V23b B 317、V23 推理 314、V23c 313。v1 与 v2 不可直接比较。详见 [610-v2 报告](docs/bench/board610-v2-20261228.md)。
- **V24（raw 233k base 全参 SFT）**：137,239 行 / 20.85M tokens（推理域 90,375 行 / 14.66M = 70.3% + 29.7% SFT-10.2 replay），5000 步 ≈ 0.98 epoch，lr 1e-6、warmup 150、78 分 22 秒，末 loss 1.5428。相对 raw base 权重：MLP 0.421%、attention 0.549%、embedding 2.708%（全部参数变化）。结果：610-v2 **325**（五臂最高）、算术 holdout **35/198**、HardBench 27/90（arith 8/30）、GSM8K-CN **34/300**（已测臂最高）、科目卷 26/76；仍是“略好于 base”，不是强专家，算术 holdout 低于 V23c 的 40；故事小卷 25 vs base 33（replay 排除了 e_creative 可能是原因）。详见 [V24 报告](docs/bench/v24-frombase-sft-20261228.md)。
- **V25（from-base 全参，算术加重 + 恢复 creative replay）**：86,357 行 / 11.25M tokens（算术桶 3.54M = 域内 45%，replay 30% 含 creative），3,300 步、51 分 57 秒，末 loss 1.3980。结果：610-v2 315、算术 holdout 34/198、HardBench 29/90、GSM 38/300（已测最高）、科目卷 25/76、v25 小卷 143/360（10 臂最高）。算术份额从总量 16.7% 提到 31.5% 但 holdout 没动（35→34）。[V25 报告](docs/bench/v25-frombase-sft-20261228.md)。
- **V26（from-base MLP + LoRA attention，数据同 V25）**：q/k/v/o 挂 rank-8 LoRA + MLP 全训，3,300 步、51 分 07 秒；相对 raw 权重：MLP 0.255%、attention 4.326%、embedding 0。结果：算术 36/198、610-v2 296、HardBench 24/90、GSM 19/300、科目卷 23/76、v26 小卷 211/600——from-base LoRA 不如全参 SFT。
- **V27 / V27-2x（算术+逻辑 = 总 token 80%）**：V27 92,598 行 / 7.66M tokens（1900 步、30 分钟）→ 算术 36/198、610-v2 320；**V27-2x**（数据翻倍：163,484 行 / 15.27M = 逻辑 80k + 新竖式 v3 12,750 行，replay 28% 全桶保留，3750 步、59 分钟）→ **算术 holdout 67/198（33.8%）**（+40 vs base、+27 vs V23c）——首个大幅专家信号——610-v2 310、HardBench 29/90、GSM 32/300、科目卷 23/76、v26 小卷 201/600（通用无涨、轻度遗忘：agent 38 vs base 48）；logic 小卷 27–28 没练出来（base 33，疑似训练/评测答案格式错位）。[V26–V28 报告](docs/bench/v26-v28-experts-and-probes-20261228.md)。
- **V28（英语+翻译 = 80%，79,320 行 / 3.66M，900 步）**：英语小卷 44/100（全场最高）、610 translation 27，但 610-v2 309、HardBench 20/90、GSM 26/300、科目卷 21/76；agent 33 vs base 48（−15）——目标科小幅有信号，通用掉得更多。
- **六套定向小卷 v26**（600 题、每科 100，`docs/bench/expert_probes_v26/`）：规则判分；v25 的 360 题是子集（10 个旧臂的 v26 子集分与 v25 文件完全一致）。14 臂基线（总/600）：V21 story 220、base 219、V25/V28 213、V26/V23c 211、V23 英语/V24 210、V23 推理 208、V23b A/B 202、V27-2x 201、V27 200、V21 code/tool 191。各科最高：arith 7（V27）、logic 33（base/V21 story）、english 44（V28）、codetool 41（V26/V21 code/tool）、story 56（V21 story）、safety 65（V27）。已知瑕疵：3 组重复（597 唯一）、6 道 logic 题与 general140 同题。
- **V26–V28 审计（2026-12-28）**：混合集与 summary 0 不符；SFT 配方 GO（loss mask / block-diagonal packing / tokenizer / seed 已验证）；logic 数据修复后 GO（truth 前提、conditional/syllogism 修题、题干级 exact/near 去重）。遗留：logic 8.78% 语法噪声、arith_25k 2 个同算式（ar3-080/085）、v26 3 组重复、训练裸题 vs 评测 `问：/答：` 包装、V27 的 80% 是 token 位置口径（答案 token 73.6%）。报告：[混合集](docs/bench/data-audit-mixes-20261228.md)、[SFT](docs/bench/data-audit-sft-20261228.md)、[logic](docs/bench/data-audit-logic-20261228.md)。002 清理约 173G 旧 checkpoint/语料（409G→236G 已用，`/root/_dl/cleanup_20261228.log`），当前约 250G 可用。
- **V29（Agent/工具调用 + 代码专家，from raw base，75,573 行 / 16.39M tokens，4000 步、63 分钟，末 loss 1.8528）**：domain 72.4%（codetool_v1 6.24M、code_exec_v11 3.22M、**DSH session 节选 1.48M / 2,520 行**……），replay 27.6%。结果：610-v2 **318** / agent（tool_125）**43**（base 48）/ code **8**（base 2）/ reasoning 39；HardBench 14/90；GSM 28/300；科目卷 **27/76**；probes_v26 **220/600**（codetool 41、safety 62）；算术 27/198；**61 题多步 Agent 探针 v2：22/61**（base 24、V5 clean 24、V23c 23、V21 story 23、V24–V27 20）——**Agent 专项没有赢 base**。探针 v1 的判分有“多 JSON 被贪婪正则拼坏”的 bug 和 2 处提示 bug（已修；见报告 §2.5）；610-v2 的判分本就容忍多 JSON。
- **MLP 移植的 MoE 诊断**：SFT-10.2 的 attention/embedding + **V29 MLP** → 610-v2 **329/610（全组最高）** / probes_v26 **231/600** / Agent 探针 24/61 → **V29 的 MLP 是可行的共享-attention MLP 专家候选**；**V27-2x MLP + SFT-10.2 → 算术 13/198**（全参 67/198）→ 算术能力不在 MLP 里。只复制了 84 个 MLP 张量；见报告 §2.6。
- **V30 6 专家 MLP-only MoE（top-2、SFT-10.2 共享 attention）失败**：610-v2 **308**（base 319）、GSM 20/300、reasoning 32、agent 44；router 向 V25 倾斜（top-2 26.4%），同族专家共选 lift 3–6×；MLP 快筛：V28 MLP 317（english 25 vs 26、translation 26 vs 27）、V24 MLP 318（knowledge 81 vs 89）、V5 clean MLP 307（knowledge 82 vs 89）→ 专项能力不在 MLP。**V31/V32 因此改回 raw base 全参（V27-2x 配方：~1 epoch、domain 72–76% / replay 24–28%）**：英语翻译、百科事实（已审计清理）、格式指令、逻辑推理（含代数/几何/单位换算）、更强的 Agent+代码 v2。若要合并专家，需要 LoRA-attention 专家或全参专家/权重融合，不再走 MLP-only。
- **V33/V34 英语臂（2026-12-29）**：[V33/V34 报告](docs/bench/v33-v34-english-20261229.md)。V33 翻译臂：TowerBlocks-MT 中英（18,987 条=其全部中英；全量 156,287 条是 10 个语向）+ WMT 多领域中英 7:3 → 25,345 行 / 1.34M token + replay 28%，1600 步；SFT 305 → DPO 311 → in-domain DPO2 313；translation 28→29→30/37（v5 规则）。**WMT23 留出集** COMET 0.558（base）→ 0.686（V31）→ 0.716（V33 SFT）→ 0.734（DPO）。**V34 英语补丁**为独立小臂（回译+通用英语，0.45M token、450 步）：299、english 26、probes english 43；**未达 28+**。
- **V35 代数/几何臂（2026-12-29）**：[V35/V36 报告](docs/bench/v35-v36-math-logic-20261229.md)。Chinese Reasoning v1 + math_extra（6.0M domain 中 64.2%/35.8%，replay 28%，2040 步）→ 309；**math_extra 18/198（base 27）**、arith 22/198、Chinese holdout 17/402 唯一题（4.2%）；数据审计：10,140 行=3,154 唯一题（几何 176、概率 98、逻辑 4）。**数学专家臂失败**，不要再放大模板化长答案 SFT。
- **V36 逻辑 RLVR（2026-12-29）**：[V35/V36 报告](docs/bench/v35-v36-math-logic-20261229.md)。SynLogic easy/hard + Enigmata → 5,047 题池（zh 2,999 / en 2,048）+ 970 验证；规则奖励（无 LLM judge；覆盖 SynLogic easy 27/27、hard 34/35、Enigmata 27/39 类；gold 自评 100%）。base 作 policy/ref，150 步 GRPO（8 prompts × G8 × max-new 256，micro-batch 2，lr 1e-6、KL 0.001）→ **610 281**（agent 30、english 16、safety 39、knowledge 78、reasoning 33）、probes **192**（logic **21**，base 33）、logic 300 题 **6/300=2.0% vs base 6/300=2.0%**；`used` 7/8→0–1/8、reward 0.222→0.409→~0.30 → **负结果**：通用退化 + 组内零方差停滞；短 RLVR 不是免费午餐。
- **四把尺子 / 语义审计（2026-12-29）**：[ruler decomposition](docs/bench/ruler-decomposition-20261229.md)、[semantic judge](docs/bench/semantic-judge-20261229.md)。610-v2 相对 v1 换了 **140 道 domain 知识题**（base 84/140）为 **140 道 general140**（base 69/140；65 推理 / 25 常识 / 20 格式 / 15 安全 / 8 英语 / 7 翻译），正好解释 base 334→319（旧 334 不可直接比）。同一批 610-v2：**规则 v5/v6** base 319/314；**hybrid 历史语义**（旧榜协议：规则 pass 保留、只重判规则 fail）base **341**、soup_all **357**、V29-MLP 352、soup_core 346、ties5 345、V32 340、V34 325、V35 330、V36 300；**独立历史 rubric 全题重判** base 233、V32/ties5 262、soup_all 254、V36 222；**独立严格 0/1 全题重判**（下界；部分对=0、截断）base **208**、V32 **243**、soup_all 230、V36 205。→ 208 不是旧榜语义分，也不代表退化；旧“语义重判”（246→277、468→541）是 hybrid 升级口径。general140 单独算（规则 v5）：base 69/140、V33-DPO 76 最高、soup_all 72、V32 64——总榜与通用子集不同向；窄数学/逻辑臂也没有转化（V31 逻辑+数学 v2 的 general140 算术仍 2/20）。140 题子集差异只作方向。规则 v5/v6 下 V31–V36 单臂未超过 base，但 V37 soup_all 337/333 已超过；hybrid 历史下 soup_all 357、V29-MLP 352、soup_core 346、ties5 345 高于 base 341，V32 340≈base；独立严格下 V32 243（+35）领先。以后规则 + hybrid（旧榜可比）+ 独立语义 + 专项四套并列。
- **V37 专家组合（2026-12-29）**：[V37 报告](docs/bench/v37-expert-combination-20261229.md)。新 1.5B 全参专家权重合并有效（与旧 250M/336M 结论相反）：**soup_all = 0.40 base + 0.12×[V31 知识/V31 格式/V32 Agent+代码/V33-DPO2/V34 英语补丁] → 规则 v5 337 / v6 333 / hybrid 历史 357 / 独立历史 254 / 独立严格 230**（规则/hybrid 新最高；base 319/314/341/233/208）；**soup_core = 0.50 base + 1/6×[知识/格式/Agent 代码] → 326/325/346/250/226**；**TIES v2（trim 0.2）→ 321/323/345/262/227**，规则/hybrid 下低于 soup。任务向量余弦全正 0.53–0.98（翻译/英语 0.976 近冗余），TIES 无多少符号冲突可治。切换 oracle 规则 367 / 严格独立 280（6 全参专家 358/267）。→ 单模型优先权重合并，多模型可做全参专家切换（需路由器）；LoRA-attention 专家非首选（V23c 313 < base 319、V26 296）。
- **judge_v6 审计（2026-12-29）**：[审计](docs/bench/judge-v6-audit-20261229.md)。`dist/judge_v6`（保留 v5）修 translation 关键词 bug（多词关键词、短答案宽容、别名/子序列）与 tool 参数解析（日期空白、数字精确比较）；37 臂重打：base 319→314、V29-MLP 329→326、V33-DPO2 313→313、V34 299→300；translation 下降（base 28→21、V31 29→27、V33 28→27、DPO 29→28、DPO2 30→29），agent +1–3。610 translation COMET-22：base 0.736 / V31 0.849 / V33 0.862 / DPO 0.863 / DPO2 0.871（非印尼 0.781→0.920）；**翻译主看 COMET/WMT23，610 关键词 translation 只作粗监控**。

## SFT-10 谱系结果

| 模型 | 610（`judge_v5`） |
|---|---:|
| V5 clean | 330 |
| SFT-10 final | 327 |
| SFT-10.1 best（step 1200） | 331 |
| SFT-10.2 step 1000 | 326 |
| **SFT-10.2 final（step 6000）** | **334** |

SFT-10.2 final 是 SFT-10 谱系内当时最高的 610 点估计：比 V5 clean **+4 题**。610 的配对结果是 SFT 独对 54 / V5 独对 50，exact McNemar **p = 0.769**——这是当时的新最高点估计，不是统计上稳赢，也不是全维提升。

相对 V5 clean，SFT-10.2 final 主要赢在 **agent（+7）**、**reasoning（+3）**、**translation（+2）**；主要输在 **creative（−5）**、**code（−2）**、**safety（−2）**、**knowledge（−2）**。因此两个模型的适用场景不同：

- **SFT-10.2 final**：已发布的通用基线，也是 SFT-10 谱系内偏 agent、推理和翻译的候选。
- **V5 clean**：更好的短答/合规与创作基线；creative 仍以 18/30 对 13/30 领先，也保留了旧的语义分。

外部评测和快速评测子集这里不重复展开；这些 SFT-10 结果和局限都在 [技术报告](paper/paper.pdf) 与 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) 中。

## 训练

### 预训练与知识 CPT

- **预训练：** 2 × A800 80GB 上共 45.8B token（41.5B 主训练 + 4.3B 退火），约 21.6k token/s，得到 raw 233k 基座。
- **V19 知识 CPT：** 从 raw 233k 基座续训 +2.5B token（到 step 245,716）：1.664B 新料（reasoning 698.8M、英文 467.8M、过滤后的中文百科 497.4M）+ 0.836B 旧 clean 核心；所有 profile 都少于 1 遍。
- **V19 SFT-2：** 两阶段 SFT（201,257 条通用数据，再 12,977 条官方格式 MCQ）是知识向的 SFT 基线。外部评测仍是已记录的弱项，不作为这里的宣传指标。

### SFT-10.2 final

- **数据：** 307,680 行 / 248,182 个唯一 prompt / 52.38M token。配比：清洗后的 SFT-10 全量 223,530 行（已含一份 `e_creative` 10,194 行）+ 之前漏收的 E 安全/EQ 数据 24,652 行 ×3 + 再加一份 `e_creative`（10,194 行）= 307,680 行。清除了旧的劣质 safety/empathy 桶、名字/persona 串味，并删掉 2 条已知近似 replay 题。
- **训练：** raw 233k 初始化；6,000 个 packed step，batch 2 × 2048，lr 1e-6，warmup 100，block-diagonal attention mask，no replacement；末 loss 1.9589。
- **没有使用坏答案 SFT、纠错对 SFT 或 DPO。**
- **Checkpoint：** `<CKPT_DIR>/ckpt_sft_v102_full.pt`
- **训练数据：** `<CKPT_DIR>/sft_v20/sft10_2_full_mix_v1.jsonl`

SFT-10.1 是从 SFT-10 step 8000 做的定向修复（62,648 行、2,357 步、lr 3e-7）；step 1200 的 610 达到 331，但更广的评测表现没有恢复，因此未采用。详见 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md)。

### V21 专项臂（内部）

- **V21 code/tool：** 从 V20 code/tool（raw 233k 谱系）初始化。数据 15,035 行 / 1.39M token 位置：50% 严格格式 arith/table/calc/tool/一行 Python，30% SFT-10.2 replay，20% 原 code/tool replay；剔除了 21 条与 HardBench v1 题面重合的生成行。2,000 步，batch 2 × 2048，lr 5e-7，warmup 100，no replacement；末 loss 1.5538。
- **V21 story：** 从 SFT-10.2 final 初始化。数据 15,022 行 / 4.36M 位置：70% 故事（5,186 行；长/中篇 fiction 约占故事 token 的 63%）+ 30% 通用/安全/agent replay。3,000 步，batch 1 × 4096，lr 3e-7，warmup 100，no replacement；末 loss 2.1617。

### V22 MoE Phase 1（内部）

- 4 个专家，共享 SFT-10.2 的 attention / embedding / norm；专家 MLP 来自 SFT-10.2、V5 clean、V21 code/tool 和 V21 story。
- top-2 路由，`norm_topk_prob=True`，aux loss 系数 0.01，gate 初始化为 `N(0, 0.02)`，总参数 4.49B。
- top-1 只作为推理诊断，从未作为训练配置：在 `norm_topk_prob=True` 下，唯一被选中专家的权重归一化为 1，gate 失去经专家权重回传的任务感知梯度。
- 仅训练 router：3,000 步，batch 4 × 2048，lr 1e-3，训练集 4M token 位置（general 35%、code/tool 25%、story 25%、creative 15%）。共享层和专家权重全部冻结，只训练 258,048 个 gate 参数。
- 初始 router 610 = 335；gate 训练后 = 341。结果、路由分析和负结果见 [V22 MoE 报告](docs/bench/moe-v22-phase1-20261227.md)。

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

- **Token：** 45.8B（主训练 41.5B + 退火 4.3B）。按 20×N 经验规则，1.51B 参数对应约 30.3B；45.8B 约为其 1.5 倍，是有意的小模型 over-train，用训练算力换推理成本。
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
- 负结果保留在 README：SFT-10.1 在 step 1200 达到 331/610 但未采用；V7d 故事 1.20/5；V22 MoE 丢失专项能力；top-1 推理没有帮助。
- 故障域与 NCCL 事件历史保存在归档运行日志中，这里不展开。

### MinHash 去重与 PII

- **MinHash / 近重复：** 语料工具对文档做 token 5-gram 的 MinHash（32 置换、16 band × 2 row）加 LSH 与并查集，产出每个 profile 的 `dedup_keep.npy`；归档的 v21 账本记录 **35/35 个 profile 已处理**，代码、法律等 profile 删除率很高。多个 SFT 构建器和审计也使用 MinHash/LSH 做题面/答案的近似重复检查。覆盖并不统一：部分来源（如 OpenMathReasoning 的 problem 去重）只做精确 hash，残余近重复风险按数据集审计。
- **PII / 密钥：** 文档级清洗会整篇丢弃含手机号、18 位身份证、邮箱、QQ/微信联系方式的文本；agent 日志构建器用正则脱敏 HF/API/GH/AWS/GCP/Slack token、私钥、密码、手机号、身份证和邮箱；RAG 构建器使用同一套人名/金额脱敏规则。审计后，V19 CPT 剔除了含法院文书 PII 的 CWT/法律来源。这些是正则/规则过滤，不是完整的 NER 模型：不能保证 100% 召回，部分网页/法律文本中仍有残余非正式 PII 风险。实现见 [去重工具](ops/corpus/_dedup_profile_gpu.py)、[PII 清洗器](ops/corpus/_clean_bins.py)、[agent 日志脱敏器](ops/corpus/_build_dsh_agent_logs.py) 与 [v21 账本](docs/_archive-20261123/v21-配额与掩码-30B.md)。

## 能力与局限

**相对擅长**

- **V21 code/tool** 是当前代码/工具专家：610 339；HardBench v1 33/90；code 21/30；tool arith 26/30、table 10/10。
- **V21 story** 是当前短/中篇故事候选：610 337；30 题 creative 探针均值 268 字，高于 SFT-10.2 的 143 字。
- **SFT-10.2 final** 仍是已发布的通用基线；**V5 clean** 是短答/合规与创作参考。
- **V22 MoE** 是当前内部 610 最高点（341），并提升了部分通用维度（reasoning 21/47），但见下面的局限。

**还不够好**

- **长篇故事。** V21 story 改善了短/中篇，但 raw 长探针为 583/259/496 字、Q&A 长探针为 198/675/756 字；10 条 creative 里有 3 条不足 120 字。它还不是可靠的 2000 字以上故事模型，V7d 更弱（1.20/5）。
- **强推理和算术。** HardBench arith 最高 12/30、table 最高 5/20；610 reasoning 最高 21/47。第一版 V23 MLP-only 推理/算术专家（610 332；reasoning 17/47；算术 holdout 修正判分后 25/198，基座 27/198）没有超过 SFT-10.2 基座，外部评测也仍弱。
- **英语和翻译。** 单臂最高 610 English 24/30、translation 20–22/30；V22 MoE 的 English 掉到 19/30。V23 MLP-only 英语/翻译专家为 19/30 和 18/30，也没有超过基座；目前还没有可靠的专项英语/翻译专家。
- **MoE 还不是专家能力叠加。** V22 MoE 610 341，但对比 V21 code/tool 339，其 HardBench 27/90（对 33/90）、故事探针 182 字（对 268 字）都更差。top-1 推理也没有帮助（HardBench 27/90，creative 156 字）。router 学到了领域偏向，但混合与共享 attention 稀释了专项优势。V23 6 专家 MoE 加入两个近似基座的 MLP-only 专家后为 335（部分联合微调 339），仍低于 V22 的 341；gate 稳定（无死专家），但新专家没有新增能力。
- **代码与严格指令遵循。** V21 code/tool 在 610 code 为 8/25、HardBench-code 为 21/30，但这仍是 1.5B 模型，离闭源模型有明显差距。
- **统计确定性。** 历史上 SFT-10.2 比 V5 clean 高的 4 题在噪声内（p=0.769）；V21/V22 之间 2–4 题的差距同样落在尺子噪声内。这里不宣称新的统计显著性。
- **产品安全。** 还没有红队；Hugging Face 导出是研究预览 checkpoint，不是经过安全评审的发布版。V22 MoE 的 safety 为 35/49（V21 code/tool 为 39/49），抽查中 self-harm/危机场景的回应更弱。服务路径有确定性的前置危机闸门，但那是安全网，不是完整策略。高风险法律、医疗、金融建议必须人工复核。

## 评测

- **610 clean**：内部 12 维回归榜。当前主口径是确定性的 `judge_v5` 规则分；旧语义分单独报告。当前内部规则最高为 **V22 MoE 341/610**；V21 code/tool 339、V21 story 337、已发布的 SFT-10.2 final 334、V5 clean 330（旧语义 361）。这些都是同一冻结尺子的点估计，不是显著性结论。**2026-12-28 起，专家/算术臂的主通用分改为 610-core（470 题 = 610 减去 140 道专业 `domain` 题，占原卷 23%）**；旧 610 保留为历史口径，domain 单独作诊断。610-core 下：V23 6 专家联合微调 **259/470**、V22 MoE 258、V21 code/tool 256、V23b B 256、V23b A 255、SFT-10.2 250、V23 推理 252、V23 英语 248。构成、`--core-exclude` 与完整表见 [610-core 报告](docs/bench/board610-core-20261228.md)。另建了 **610-v2**：用 140 道全新通用能力题替换原 140 道 domain（仍 610 题、无 domain）：base 319、V23b B 317、V23 推理 314、V23c 313（[610-v2 报告](docs/bench/board610-v2-20261228.md)）。
- **HardBench v1**：90 道确定性题（arith 30、table 20、inject 12、benign 8、agent 20）。V11 37/90、V21 code/tool 33/90、V22 MoE 27/90；V21 code/tool 的 HardBench-code 为 21/30，tool arith/table 为 26/30 和 10/10。
- **内部 30 题故事探针**：greedy 表面指标加人工阅读。V21 story creative 均值 268 字，V22 MoE 182 字，SFT-10.2 143 字。这不是 LLM judge 的替代品；V21/V22 还没有跑官方 0–5 分 judge。
- **Pilot-50**：知识、推理、安全、写作、产品五类 ×10 题；确定性判据 + rubric。V5 clean 24/50，V11 27/50，V7d 23/50。
- **尺子噪声**：重测一致性 Cohen's κ = 0.990（608/610 一致，±2 题）；题目抽样 95% 区间 ±19.5 题（±3.2 个百分点）。judge 版本不可互换，分数只能在同一冻结尺子内比较。
- **外部评测和快速子集**：CMMLU、GSM8K 等外部评测的记录在 [技术报告](paper/paper.pdf) 中。它们目前还不具竞争力，因此 README 仍以内部 610 榜作为主要回归信号，不把这些成绩当成卖点。

我们报告负结果和不显著的增益。[技术报告](paper/paper.pdf)、[SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) 中有尺子、配对检验、数据审计和负结果的详细记录。

## 使用

### Hugging Face（SFT-10.2 final）

SFT-10.2 final 权重可作为标准 Transformers checkpoint 加载：[`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)。导出使用原生 `Qwen3ForCausalLM` 架构，无需 `trust_remote_code`；与源 checkpoint 的 logits 一致性为余弦 0.999833、最大绝对差 0.2923。

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "WILL-GSL/Laniakea-1.5B-from-scratch"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModelForCausalLM.from_pretrained(
    repo_id, torch_dtype=torch.bfloat16, device_map="auto"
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

### 自定义 PyTorch checkpoint（其余臂）

其余臂是训练机 `<CKPT_DIR>` 下的内部 checkpoint，未再分发。V5 clean、V19 SFT-2、V11 HardBench、V7d、V21 code/tool、V21 story 以及两个 V23 MLP-only 专家使用自定义 `.pt` 格式（`model` state_dict + `meta`），由本仓库的 runner 加载；V22 与 V23 MoE 是 `Qwen3MoeForCausalLM` safetensors 目录（配自训 65k tokenizer），均不在 Hugging Face 上。

```bash
# 仓库冒烟测试
python -m pytest -q
```

具体训练命令、checkpoint 路径和评测日志见 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md)、[V21 专项臂报告](docs/bench/v21-expert-arms-20261227.md)、[V22 MoE 报告](docs/bench/moe-v22-phase1-20261227.md)、[V23 专家报告](docs/bench/v23-expert-arms-20261227.md)、[V23 6 专家 MoE 报告](docs/bench/moe-v23-6expert-20261227.md) 与 [技术报告](paper/paper.pdf)；checkpoint 和日志不在 git 中，仍保存在训练机上。

## 文档

- [技术报告 — PDF](paper/paper.pdf) · [LaTeX 源码](paper/paper.tex)
- [最新 SFT-10.1/10.2 审计](docs/audit/sft10-1-sft10-2-20261225.md)
- [V21 专项臂](docs/bench/v21-expert-arms-20261227.md) · [V21 故事样例](docs/bench/v21-story-examples-20261227.md) · [V22 MoE Phase 1](docs/bench/moe-v22-phase1-20261227.md)
- [V23 MLP-only 专家](docs/bench/v23-expert-arms-20261227.md) · [V23 6 专家 MoE 与低 lr 联合微调](docs/bench/moe-v23-6expert-20261227.md) · [V23 专家科目卷](docs/bench/expert_suite_v23.jsonl)
- [V19 knowledge-CPT / SFT 记录](docs/sft/sft-v19-cmmlu-20261223.md)
- [V5 clean 榜单](docs/bench/board610_v5clean_20261217.md) · [V11 HardBench](docs/bench/v11-hardbench-20261217.md) · [Pilot-50](docs/bench/smallmodel-pilot-v1/README.md)
- [模型卡](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [部署说明](docs/deploy/k8s.md)
- [英文 README](README.md) · [归档 README](docs/_archive-README-20261221.md)（旧版完整运行日志）

## 仓库结构

```text
ops/train/      预训练与 SFT 训练器、采样器和数据管线
ops/eval/       610 / HardBench / CMMLU / 代码执行评测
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

- [x] Hugging Face safetensors + `config.json` + tokenizer 文件（SFT-10.2 final，[WILL-GSL/Laniakea-1.5B-from-scratch](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)）
- [x] 同基座 V21 code/tool、V21 story 专项臂训练与评测（内部）
- [x] V22 MoE Phase 1：4 专家 + top-2 路由，610 / HardBench / 故事探针评测（内部）
- [ ] GGUF / 4-bit 量化（面向已发布的 SFT-10.2 导出；11 月臂已有 q4_k_m 测试，见技术报告）
- [ ] 可复现 610 / 外部评测的公开评测 runner
- [ ] 红队测试与安全策略文档
- [ ] same-`b2` 重启对照与 seed 研究（技术报告中尚未完成的项目）
- [x] V23 第一版 MLP-only 专家：推理/算术（3000 步）与英语/翻译（2000 步），lr 4e-7 —— 数据配比、质量门与评测（欠拟合：610 332/330；MLP 相对 L2 0.14%/0.16%）
- [x] V23 6 专家 MoE：随机 gate N(0,0.02)、aux 0.02、top-2、6000 步 router-only 训练并监控每专家 gate/负载；610 335（V22 341），无死专家（内部）
- [x] V23 低 lr 联合微调试验：全部 attention + 最后 2 层 + router（0.797B 可训练），1000 步；610 339（+4，噪声内）；HardBench/GSM/算术/科目卷无收益
- [x] V23 竖式补课臂：推理专家 + `scratch_vertical`（9,783 行）+ 30% replay，MLP-only lr 2e-6、1500 步；610 336、算术加法 7/33（基座 0–1/33）、总 holdout 21/198；attention 仍冻结（内部）
- [x] V23b 推理复训：A（原推理混合集、lr 2e-6、1500 步）610 339 / 算术 holdout 30/198 / GSM 19/300；B（+ 扩展竖式桶，占域内 22%、总 tokens 15.4%）610 340 / 30/198 / GSM 30/300 / 科目卷 26/76；attention 仍冻结（内部）
- [x] V23c LoRA attention 臂（SFT-10.2 起）：MLP + rank-8 LoRA（q/k/v/o）、1500 步；算术 holdout 40/198、610-v2 313（base 319）、HardBench 26/90、GSM 27/300、六套小卷 43/144（base 46）（内部）
- [x] V24：raw 233k base 全参 SFT，137,239 行 / 20.85M tokens、5000 步；610-v2 325（base 319）、算术 holdout 35/198、HardBench 27/90（arith 8/30）、GSM 34/300、科目卷 26/76（内部）
- [x] V25 from-base 算术加重 SFT + creative replay：610-v2 315、算术 34/198、GSM 38/300、v25 小卷 143/360；11 臂 610-v2 补跑（V21 code/tool 323、V5 clean 320、V21 story 313……）（内部）
- [x] V26 from-base MLP+LoRA attention：610-v2 296、算术 36/198、v26 小卷 211/600——from-base LoRA 不如全参 SFT（内部）
- [x] V27 / V27-2x 算术+逻辑（80% tokens）：V27 320/610、算术 36；**V27-2x 数据翻倍 + replay 28% → 算术 holdout 67/198（33.8%）**、610-v2 310（内部）
- [x] V28 英语+翻译（80%）：610-v2 309、英语小卷 44/100、agent 33（内部）
- [x] v26 六套小卷基线（600 题、每科 100、14 臂）与三份数据审计（混合集 / SFT / logic）（内部）
- [x] V29 Agent/工具调用 + 代码专家：610-v2 318（agent 43 vs base 48、code 8、reasoning 39）、probes_v26 220/600（codetool 41）、61 题多步 Agent 探针 22/61（base 24）；**MLP 移植 V29 on SFT-10.2：610-v2 329 / probes_v26 231**；V27-2x MLP 移植算术 13/198（内部）
- [x] V30 6 专家 MLP-only MoE：610-v2 308（base 319）、GSM 20/300、agent 44、reasoning 32；router/共选 + MLP 移植快筛 → MLP-only MoE 不可行（内部）
- [x] V31/V32 全参新臂（V27-2x 配方）：百科事实 313（knowledge 91/112 新高）、格式指令 316（fmt 22/35 新高、eq 18/18）、Agent+代码 v2 319（code 9/25 新高、codetool 探针 42 新高、HardBench 26/90）、英语翻译 309（翻译 29/37 并列最高、zh↔en 28/31）、逻辑+数学 v1 306（失败）/ v2 303（reasoning 37、arith 56/198；logic 探针 22、math_extra 20/198）；数据审计：kb_baike 已剔除，百科 mix 150,003 行/13.25M；top-1 消融 313（内部）
- [x] 逻辑/数学下一形态（跑完，均失败）：V36 RLVR（SynLogic/Enigmata）→ 610 281、probes logic 21（base 33）、logic 300 6/300=2.0%，训练 `used` 0–1/8 停滞；V35 代数/几何（Chinese Reasoning v1：10,140 行=3,154 唯一题）→ math_extra 18/198（base 27）、Chinese holdout 17/402 唯一题。下一步：按组内奖励方差筛 RL 题、从更强 logic SFT 起点；数学需可验证短答数据（不要长答案模板）、加回算术，或用 final-answer RLVR；R1-distill Math/STEM、Math23K/Ape210K 未试
- [x] 英语臂重训：V33 用真平行数据（TowerBlocks-MT 中英 + WMT 多领域 7:3）→ WMT23 留出集 COMET 0.558→0.716，DPO→0.734，610 translation 28→30（DPO2）；V34 独立英语补丁 → 610 english 22→26、probes english 43（V28 44 仍最高）。未完成：english 28+（需更好的英语通用数据，或翻译臂→英语臂跨臂蒸馏）
- [x] MoE/组合下一步：V37 权重合并在 1.5B 全参臂上有效——soup_all 规则 337 / 语义 230（规则新最高），soup_core 326/226；delta 余弦 0.53–0.98 全正；切换 oracle 6 专家 规则 358 / 语义 267（需路由器）；LoRA-attention 专家非首选。下一步：权重搜索 soup（加 V32/V28/V29-MLP、调权重）、task arithmetic/TIES 扫描、切换路由器
- [ ] V23c/V24 专家重训后再滚 6 专家 MoE；V22 4 专家（341）仍是当前内部最高点（610 v1）
- [ ] 内部打包 V5 clean、V21 code/tool、V21 story、V23 专家、V23 竖式补课、V11、V7d、V19、V22 MoE、V23 MoE
- [ ] 补预训练单卡显存/吞吐与故障域报告（文档分析建议的记录项）
