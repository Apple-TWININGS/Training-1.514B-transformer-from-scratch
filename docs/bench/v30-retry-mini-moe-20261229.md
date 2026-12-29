# V30 路线重试方案：微型 DeepSeekMoE + attention-delta 专家（V31，2026-12-29）

> 状态：**方案，未执行**。目标不是推翻 DeepSeekMoE/OLMoE 的结论，而是在我们 1.5B、4K、单卡 A800、45.8B token 的现实约束下，给 V30 路线一次对症的复测。
> 依据：[V30 报告](v30-moe-20261228.md)、[V22/V23 记录](moe-v23-6expert-20261227.md)、[MoE 路由离线评估](moe-routing-20261229.md)、内部 MLP-only 快筛结果；外部参考 OLMoE、DeepSeekMoE、Qwen1.5-MoE、Sparse Upcycling。

## 0. 一句话方案

**先不重训专家、不重做 router。先补一个 never-fail 的 shared anchor（V29-MLP），只让 top-1 专家在残差上“加分”；同时先测清楚 MLP-only 专家的逐维上界。若 anchor+top-1 仍不涨，再把专家的 attention 也做成低秩 delta（V31c），这才是 V30 根因“专项能力不在 MLP”对应的一步。** MLA、device-limited routing、64 专家从零预训练在这个尺寸/单卡条件下先不上。

## 1. 为什么 V30 还不能算“完全证伪”

V30 的失败是实的：6 专家 top-2 610-v2 **308**（base 319、V29-MLP 329），top-1 也只到 **313**；router 无死专家，但同族专家共选（lift 3–6×），reward 被 MLP 集成主导；MLP 移植只保留 V29 的通用增益，V27-2x 的算术 67/198 在 MLP-only 掉到 13/198，V24 知识 89→81、V28 翻译 27→26、V5 知识 89→82。

但这些失败**同时混了三件事**，所以不能直接推出“MoE 路线没救”：

1. **专家本身不含专项能力**（MLP 移植掉了 attention 侧的能力）——这是主因；
2. **top-2 混合有损**（top-1 仍差 16 分到 V29-MLP）；
3. **组网方式没有保底**（六个 MLP 中只有 V29 是正增益，其余全是负资产，却没有 always-on 的锚点）。

我们在现有 4 个 MLP-only 专家上算了逐维 oracle：v29/v24/v28/v5 MLP 的 610-v2 分别是 329/318/317/307，**逐维 oracle 是 342**（比 V29-MLP 高 13 题：translation 29、safety 47、reasoning 43、creative 16、eq 17 等）。这只是 4 个专家、且是“不可达的上界”，但至少说明 **MLP 层内还有一点可拿的空间**；真正的问题是 router 和混合方式能不能在不损失 29 开头通用能力的情况下拿到它。

> 对照：MoE 路由离线评估里，8 个全参专家 + soup 的逐维 oracle 371、当前单模型 351；规则 router 342、TF-IDF 分类器（维度准确率 95.6%）346、嵌套 CV 均值 351.8。**即使把全参专家拿满，路由器也还没找到稳定净收益**。所以本方案的目标是“先用最小代价拿 MLP 内的一点点”，不是再做一个大 router。

## 2. 前人哪些经验能“微缩”到我们 1.5B

### 2.1 能上、而且对症的

- **共享专家隔离（DeepSeekMoE）**：always-on 共享专家承接公共知识，减少 routed experts 的冗余。微缩版 = 把 **V29-MLP**（我们唯一正的 MLP 移植点，329）作为 always-on anchor，只让 top-1 专家做残差。OLMoE 的受控实验里 shared experts 没有收益，所以这是**假设**而不是定论；我们自己的 V30 恰好是“只有 V29 MLP 正、其他 MLP 负”，值得做一个受控的 shared-anchor 实验。
- **细粒度专家（DeepSeekMoE / OLMoE）**：把大专家切小、路由组合更灵活。微缩版只能先做“结构切分近似”——把各专家的 MLP 隐层 5120 切成两个 2560 的半专家，top-2 选半专家；这不等同于从头训练的细粒度专家，必须作为 S1b 的对照实测。OLMoE 用 64 个小专家 top-8，同时用了 5T token；我们只有 45.8B token，**不能指望靠多专家从零学会**。
- **Top-1 + token-choice / 负载均衡**：V30 自己的 top-1 比 top-2 高 5 题；OLMoE 也发现 dropless token-choice 优于 expert-choice。V30 没有死专家，所以问题不是负载塌缩，而是“同族共选 → 冗余混合”；top-1 + anchor 正是去掉共选。
- **Sparse Upcycling / Qwen1.5-MoE 式 upcycle**：Qwen1.5-MoE 从 Qwen-1.8B upcycle 到 14.3B total/2.7B active，用约 25% 的 7B 训练资源达到 7B 水平。对应我们：不要重训 1.5B 底座，复用 SFT-10.2 和现有全参专家；把“专家的 attention 差异”通过低秩 delta 注入，而不是重做一次预训练。

### 2.2 能上、但不先做的

- **MLA（DeepSeek-V2）**：它是为 128K 长上下文和 KV cache/显存服务的；DeepSeek-V2 是 236B total/21B active。我们 4K、1.5B、单卡 eval，KV cache 不是瓶颈；换 MLA 等于改 attention 后重训，**投入产出不成立**。如果未来从零预训练 8K+ 长上下文版本，再讨论。
- **device-limited routing**：解决多卡 expert parallel 的通信；我们单张 A800，没有可省的跨设备通信。**直接跳过**。
- **64 专家/细粒度从头预训练**：OLMoE 的 5T token 是我们的 100 倍以上（我们的 45.8B），而且我们单卡。可以借它的结构思想，不能借它的训练预算。

### 2.3 我们自己的证据如何约束设计

- 专家必须带 **attention 侧能力**：V30 的 MLP 移植直接证明，V27-2x 的算术、V24 的知识、V28/V33 的翻译在只搬 MLP 后基本消失。只换 MLP 的方案（包括 shared anchor）**最多只能拿通用/路由的边际增益**；要真正专项，必须让专家带 attention。
- **不要重复 top-2**：308→313（top-1）说明混合有损；先把“保底 + top-1 残差”验证清楚。
- **路由器不是主瓶颈**：离线 95.6% 维度准确率仍只有 346；把 router 做复杂不如先把专家能力补齐。因此 S1 先不加复杂的 router 监督，只加 anchor 残差门。
- **同族共选是症状**：V30 top-2 的 code_tool 1+4 19.7%（lift 3.85）、reasoning 2+3 14.9%（lift 3.20）；top-1 + anchor 能直接消除“两个同族同时选”问题。

## 3. V31 分阶段方案

### S0（诊断，先于任何新训练；约 40–60 分钟 GPU）

目的：把“V30 的 6 个专家各自的 MLP-only 能力”补齐，确认真实上界，而不是拿 4 臂 oracle 当作六臂结论。

1. 对 V30 实际 6 个专家（报告顺序：sft102、V29、V27-2x、V25、V21 codetool、V21 story）做 MLP-only 单臂评测：
   - 已有：V29 MLP 329、V24 MLP 318、V28 MLP 317、V5clean MLP 307；V27-2x MLP 只有 arith holdout 13/198；
   - 缺：V25、V21 codetool、V21 story、V27-2x 的 610-v2（以及目标探针）。
2. 统一评测：**610-v2**（与 V30 对齐）+ `arith_holdout`（198）+ `expert_suite_v23`/`probes_v26` + 61 题 Agent 探针 + WMT23（如要测翻译）；避免只看一个总数。
3. 输出：
   - 6 个 MLP-only 的逐维表；
   - **逐维 oracle**（包括 V29-MLP anchor 与各专家）和每个专家的“可加分量”；
   - 每个专家相对 V29-MLP 的 domain 增益（只保留能重复的 +2 以上）。
4. **Go/No-Go**：
   - 如果六臂逐维 oracle 相对 V29-MLP 329 的增量仍只有个位数（比如 <+5），则 V30 的“现有 MLP 专家”路线基本没有可路由的空间；S1 可以只做一次“保底/无增益不劣”验证后停；
   - 如果某些专家在目标维稳定 +3~+5（例如 V28 reasoning 43 vs V29 40、V24 translation 29 vs 26），进入 S1，只把这些专家放进 routed 集。

### S1（V31a：shared anchor + top-1 residual；约 1–1.5 小时 GPU）

**架构（在 V30 6.62B 模型上改，不换底座）**

- 共享：SFT-10.2 的 attention/embedding/norm（同 V30）。
- **always-on anchor**：V29-MLP（专家 e1），直接作为通用 MLP 路径。
- **routed experts**：其余 5 个 MLP（可先只保留 S0 中确有 domain 增益的 3~4 个）。
- 路由：每个 token、每层 top-1 选一个 routed expert；输出
  `mlp(x) = anchor(x) + g_k(x) * routed_k(x)`，
  其中 `g_k` 是 gate（sigmoid/softmax 权重），**初始化 g≈0**（或初始 logits 让 V29 anchor 近似独占），这样初始模型≈V29-MLP 329，避免随机 router 起步掉到 300 以下。
- 训练：只训练每层 gate（+可选 scalar 门控）；专家和 backbone **先冻结**；数据用平衡的 `router_mix_v23`（按组均衡，避免 V25 这类被过用）；损失 = answer-token LM loss + aux（0.02）；**按推理 top-1 训练**（不是训练 top-2 再推理 top-1）。
- （可选 A/B，见 §6）把 aux 0.02 换成 DeepSeek-V3 式 **bias 动态调路由的 aux-free** 版本：给每个专家一个只参与 top-k 选择、不参与门控值的 bias，按负载超/欠调；看 308<329 里有多少是 aux 造成的。V30 没有死专家，预期只是路由稳定性，不是主因。
- 关键对照：
  - A0：V29-MLP 329（已有，anchor-only 上界下界）；
  - A1：V31a（anchor + top-1 残差）；
  - 可选 A2：无 anchor、top-1 only（≈V30 top-1 313），仅作对照；
  - 可选 A3：anchor 用 SFT-10.2 MLP 而不是 V29-MLP，检验 anchor 选择的影响。
- 评测：610-v2 为主（目标与 329 同尺子），610-v3 为辅；arith holdout、probes_v26、Agent 61、translation/WMT（若 anchor+routed 里有 translation 专家）。**不宣称显著性；先看配对变化和是否复现。**
- **Go/No-Go**：
  - 610-v2 **≤329**：说明 V30 的 MLP-only 加 router 到顶了；记录负结果，只有 S2（attention）才值得再试；
  - 610-v2 **330–334**：小幅；至少在一个目标维稳定 +3 且无大退化，才做 S1b/S2；
  - **≥335**：值得做 S1b（fine-grained）和 S2（attention delta），以 610-v3 和外部为第二轮。
- 代码量：需要给现有 MoE 层加 always-on anchor 分支（当前 V30 的 `Qwen3Moe` 只有 routed experts）；预计是 1 个模型类的小改 + 一个 gate 训练循环，约半天工程。若现有 config 支持 shared_expert，则更快；否则不要把它当作已有开关。

### S1b（细粒度，可选；只有 S1a 有正信号才做；约 1 小时 GPU）

- 对 5 个 routed 专家的 MLP 隐层 5120 做 **两半切分**（各 2560），得到 10 个半专家；anchor 仍 always-on；**top-2 半专家**（active MLP 计算量≈anchor + 1 个完整专家，同 V31a）。
- 这是 DeepSeekMoE“细粒度专家分割”的结构近似，但**半专家没有重新训练**；它的价值在于验证“更细的路由组合”是否能缓和同族共选，而不是指望它补 attention 能力。
- 如果 V31b 不优于 V31a（或仅 1–2 题），就放弃 fine-grained 这条微缩实现；不要为了复刻论文继续增加专家数。

### S2（V31c：attention-delta 专家；S1 有 route 正信号才做；工程 1–3 天）

这是真正对症 V30 根因的一步：**把全参专家带有的 attention 差异做成低秩专家 delta**。

- 对每个要保留的全参专家（如 V27-2x、V24、V28、V33-DPO2）：
  - 计算它相对共享 SFT-10.2 的 attention 投影差 `ΔW = W_expert − W_shared`（q/k/v/o，QK-norm 可选）；
  - 做截断 SVD/lora 分解，存 rank r（先测 r=16/32/64/128 的能量占比；若 128 仍补不住，改训练 LoRA 或放弃该专家）；
  - 在前向中对 token 的 q/k/v/o 加 `ΔW` 的低秩分支（共享 attention 的 head 结构不变；top-1 下每个 token 用一个专家的 delta）。
- **路由注意**：MLP router 在 attention 之后，不能直接给 attention 用；要么在层首用 `x` 单独加一个 pre-attention gate，要么先用 **sequence-level** 专家选择（整个 prompt 选一个 attention 专家；对翻译/算术这类任务足够，且更接近领域专家）。先做 sequence-level 原型，跑通再考虑 token-level。
- 训练：先冻结 base/专家，只训练 pre-attention gate（和按需的 LoRA 缩放）；初始化 delta 为 0 或直接加载 SVD 的 ΔW。
- 验收（比 610 总分更关键）：
  - 算术：`arith_holdout` 从 V30 的 29/198（或 V27-2x MLP-only 13）恢复到接近 V27-2x 全参 67/198，同时 610-v2 ≥ 329（或 V31a）；
  - 翻译：WMT23 COMET 接近 V33-DPO 的 0.734（V29-MLP anchor 基线要先测）；
  - 知识：CMMLU 不是这一轮目标（全量外部才 23.1%，别用内部高估）。
  - 如果 attention delta 能把 V27-2x 的算术从 13 拉回 40+，同时 610-v2 不掉，那 V30 路线才算“救活”；否则接受“post-hoc MLP 专家不可行”，转向全参专家/独立模型切换（BTM/DEMix 风格）或结束 MoE 研究。
- 成本：SVD 可在 CPU 逐层做；改造 attention 路径与 pre-attention gate 是主要工程。没有新的预训练。若 rank 128 仍补不回来，停止在 S2，不搞全参 MoE 重训。

### S3（扩展；只有 S2 命中）

- 加更多有 attention-delta 的专家（V21 codetool、V28、V33-DPO2、V24），每次只加一个，先看外部（BFCL-400、WMT23、arith、610-v2/v3）而不是只追 610。
- 继续 top-1 + anchor，不回到 top-2；如果需要 token-level attention 专家，再评估 pre-attention gate 的代价与 KV cache 行为。
- 只有在“610-v2 ≥335 且至少一个外部/目标专维显著好于 V29-MLP”时，才考虑把 MoE 作为发布候选；否则只作内部研究负/窄正结果。

## 4. 资源与排期

| 阶段 | GPU 时间（粗估） | 主要产物 | 停止条件 |
|---|---:|---|---|
| S0 | 40–60 分钟 | 6 个 MLP-only 单臂 + 逐维 oracle | 无 MLP 内可路由空间则不再做 MLP router |
| S1a | 约 1–1.5 小时 | V31a（anchor + top-1 residual） | 610-v2 ≤329 → 停；330–334 看 domain |
| S1b | 约 1 小时 | fine-grained 半专家 top-2 | 不优于 S1a → 放弃 |
| S2 | 工程 1–3 天 + GPU 1–2 小时 | attention-delta 原型 | arith 不回、610 掉 → 停 |
| S3 | 视 S2 结果 | 多专家/外部评测 | 610-v2/v3 与外部均无增量 → 停 |

- 当前 002 队列（4h 全量 → longbudget → 算术 → UltraData IF）还在跑；本方案**不与现有作业并发**。如果优先，S0/S1a 可在 4h 全量队列结束后先插队（约 23:30 之后），但这会把 longbudget/算术后移约 2 小时；未调整现有队列。
- S0 用的单臂推理/评测脚本可以复用现有 `mlp_only_*` 评测和 `_board610_run.py`；S1a 需要改 MoE 层加 anchor，S2 需要 attention delta 的模型补丁。

## 5. 明确不做的事

1. **不重复 V30 的 top-2 6-MLP router**：已有 308/313，缺的是 anchor 与 attention 能力，不是再调 aux。
2. **不在 1.5B/45.8B token/单卡条件下从零训 MoE**：OLMoE 是 7B total/1.3B active、5T token、64 小专家；差的是 100× 数据与多卡规模。
3. **不上 MLA/device-limited routing**：前者要重训 attention，且 4K/小规模没有 KV cache 收益；后者只对多 GPU expert parallel 有意义。
4. **不把 shared expert 当必然有效**：DeepSeekMoE 主张共享专家，OLMoE 的受控实验结果相反；我们的 V31a 就是对这个分歧的受控复测。
5. **不把内部高分当外部能力**：V28/V24 知识内部高但 CMMLU-2000 23.1%；评测以 610-v2（和 V30 对齐）+ 目标探针 + 必要外部为准，不以只涨内部总分作结论。

## 6. DeepSeek V3–V4.1 线的微缩取舍（按用户提供时间线）

> V3.1/V3.2/V4/V4.1 的具体数字来自用户贴的材料，我没有独立核对；这里只判断“这个轴能不能在我们这个规模上用”。
> 原则：先问它解决的是不是我们当前的瓶颈。我们的瓶颈是 **1.5B/45.8B token 的基础能力 + 专家缺 attention 侧专长 + 路由无法稳定拿小增益**，不是 671B/14.8T token 的预训练吞吐、通信和长上下文。

| 代际 / 特性 | 它解决什么 | 在我们 1.5B / 4K / 单卡 A800 / 45.8B token 下的判断 |
|---|---|---|
| **V3 aux-free 负载均衡**（bias 动态调路由，避免 aux-loss 进主损失） | 传统 aux loss 干扰 LM 损失、专家负载不均 | **可低风险试**：V30 无死专家、CV 0.281、max/min 2.0，负载不是主因；作为 S1a 的 A/B，预期只影响路由稳定性，不能修 308<329 的主因。 |
| **V3 MTP**（多 token 预测） | 预训练数据效率、推理加速 | **本轮不上**：是训练目标而非 router 问题；要新增 MTP 头并继续预训练；与 SFT 消融混淆。以后重做 pretrain 再评估；推理不是我们现在的瓶颈。 |
| **V3 FP8 / 训练工程**（14.8T、2.788M H800 小时） | 大规模预训练吞吐与成本 | **不能/无需**：A800 无原生 FP8 加速；1.5B 用 bf16 足够；FP8、DualPipe 是多卡/大模型工程，不是我们 4K/单卡的瓶颈。 |
| **V3.1 混合推理**（think / no_think） | 同一模型支持快答与刻意推理；压缩思考 token | **可做独立后训练实验**：UltraData-SFT-2605 同时有 think/no_think；但要先看 long-budget GSM（已排队）和 4K 上限；**不要混进 V30 MoE 消融**。 |
| **V3.1 Agent 后训练**（工具/搜索/编码） | 长程任务、SWE、Agent | **窄做单轮 tool**（BFCL 61.25% 是现有最强外部项）；多步 agent 需要环境、轨迹、RL/rollout，我们 1.5B 的 agent 内部分已低于 base；MoE 不会自动补这个。 |
| **V3.2 稀疏注意力（DSA）** | 长上下文计算、API 成本 | **暂不上**：4K 上下文下 attention 不是瓶颈；要改 attention 并重训；等真正的长上下文项目再评估。 |
| **V4 百万上下文 / 压缩稀疏注意力 / KV 滑窗** | 1M 上下文、长文档/Agent | **不上**：需要长上下文预训练、位置编码/架构与极大 token；与 V30 的 MLP/路由问题无关。 |
| **V4.1 非对称 Causal Encoder-Decoder / 多模态 / KV 压缩** | 输入输出不同激活量、HBM/SSD 缓存、视觉 | **不上**：架构层改变，需从零/大规模重训；V4.1-Flash-1214 的 CUA/并行工具调用是后训练规模问题；拿不到我们 1.5B 的收益。 |
| **DeepSeekMoE 细粒度 / 共享专家 / MLA / device-limited** | 专家特化、公共知识、KV cache、多卡通信 | 见 §2：**shared anchor / top-1 / 细粒度结构近似**可试；**MLA、device-limited routing** 跳过。 |

整条 DeepSeek 线真正拉开差距的杠杆是：**规模 + 数据/预训练 + 注意力/上下文架构 + RL/Agent 后训练**。在我们的预算下，能低成本借的是：

1. **模型结构**：shared anchor、top-1、fine-grained 结构近似、aux-free 路由、低秩 attention delta；
2. **后训练**：think/no_think（先做 long-budget 验证）、单轮 tool 数据、翻译专家；
3. **明确不借**：MLA、DSA、1M 上下文、非对称 Encoder-Decoder、FP8 多卡工程、MTP 预训练目标——这些要么硬件/规模不匹配，要么必须重训，不能作为“微缩插件”使用。

**对 V30 重试的直接结论**：S0/S1a/S2 的优先级不变；S1a 最多加一个 aux-free 的 A/B；MTP、稀疏注意力、长上下文/非对称架构都不进这轮消融，否则会把“V30 路线是否有效”的变量搅乱。

## 7. 关键参考

- [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060)（1B 级 active/7B total、64 专家 top-8、5T token；路由饱和/领域与词表特化；shared experts 在其实验无效、sparse upcycling 收益有限；dropless token-choice 优于 expert-choice）
- [DeepSeekMoE: Towards Ultimate Expert Specialization](https://arxiv.org/abs/2401.06066)（细粒度专家分割 + 共享专家隔离；16B total/2.8B active 约等于 LLaMA2-7B 的 40% 计算；2B MoE 约等于 GShard 2.9B）
- [Qwen1.5-MoE-A2.7B](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B)（从 Qwen-1.8B upcycle，14.3B total/2.7B active，约 Qwen1.5-7B、25% 训练资源、1.74× 推理速度）
- [Sparse Upcycling](https://arxiv.org/abs/2212.05055)（从 dense checkpoint 初始化 MoE；用约一半 dense 预训练算力优于 dense 对照）
- [DeepSeek-V2 预览](https://arxiv.org/abs/2405.04434)（MLA、device-limited routing 属于 236B/21B、128K 长上下文与多卡通信优化；不在本尺寸优先列表）
- [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)（671B total/37B active、14.8T token；aux-free 负载均衡、MTP、FP8、DualPipe；规模与我们不同，只借思路）
- 内部：[V30 复盘](v30-moe-20261228.md)、[V23 六专家](moe-v23-6expert-20261227.md)、[MoE 路由离线评估](moe-routing-20261229.md)、[V33 翻译臂](v33-v34-english-20261229.md)
