# 内部实验臂日志（归档）

2026-12-29 从 README 移出，让首页保持模型卡，而不是实验流水。以下为历史内部结果；细节见各报告。

## 2026-12-30：V39 全参专家重试与 UltraData IF arm

- **V39 mt_en / math_cot / tool_code**（v3）：610-v3 **317 / 324 / 335**。没有跑赢各自最佳起点：mt_en WMT23 COMET **0.7192** vs V33-DPO2 **0.7385**、610 english 26/50；math_cot GSM8K-100 **15/100**、610 reasoning **31/82**（base 28），但 arith holdout **14/198**（base 27）、math_extra **19/198**（base 27），610 knowledge 79/safety 46/translation 35；tool_code BFCL-400 **265/400 = 66.25%**（与 V32 持平），610 335 < V32 337。见 [V39 报告](v39-fullparam-experts-20261230.md)。
- **UltraData IF arm**（init SFT-10.2；1200 步）：610-v3 **327**（control 326、base 333）；IFEval-150 strict **14.0%** vs control **6.67%** / base **6.0%**；loose **14.67%**；CMMLU-150 **20.67%**；GSM8K-100 **15/100**。强 IF 专项信号，不是通用增益。见 [IF 报告](ultradata-if-20261230.md)。
- **工具事故：** V39 tool_code 首次启动因 mix 中 9 个原始 U+0085 字符被 `str.splitlines()` 当作换行、JSONL 行被截断而失败；已归一化为 `\n` 后重跑。builder 已补 Unicode 行分隔符清洗。

## 历史模型家族表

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

这些臂的训练目标不同，不能拼成同一个榜单。**尤其注意：V5 clean 的旧语义 361 与上表规则分使用的是不同尺子，不能直接相减；每一对规则/语义数字同理。** V21/V22 是内部研究 checkpoint；Hugging Face 上的基线是 **SFT-10.2 final**，另已发布合并版 `v38_soup_v28_replace`，即 **SFT-Soup-from-scratch**。其余臂是训练机上的自定义 PyTorch checkpoint（`model` state_dict + `meta`）或 V22 的 Qwen3-MoE 目录，均未再分发。

## V21 专项臂与 V22 MoE（内部）

后 SFT-10 阶段从单一通用 SFT 臂转向领域专项臂，并做了第一版 MoE 原型。它们都使用同一个 raw 233k 基座，均未发布到 Hugging Face（V38 soup_v28_replace 的 SFT-Soup 权重合并版除外）。

| 臂 | 610 规则 | 专项评测 |
|---|---:|---|
| **V22 MoE** | **341** | HardBench v1 27/90；故事探针 creative 182 字 |
| **V21 code/tool** | 339 | HardBench v1 **33/90**；HardBench-code **21/30**；tool arith **26/30**、table **10/10** |
| **V21 story** | 337 | creative 14/30；30 题 creative 探针均值 268 字 |
| SFT-10.2 final（已发布） | 334 | 通用基线 |
| V5 clean | 330 | creative 18/30 |

- **V21 code/tool** 是当前代码/工具专家：610 339、HardBench 33/90。相对 V20 code/tool，HardBench +14 题、code +19 题、tool arith +26 题；相对 V11，用 4 道 HardBench 换来了更高的 610（339 vs 317）、code（21/30 vs 8/30）和 tool arith（26/30 vs 22/30）。
- **V21 story** 改善了短/中篇故事：30 题 creative 均值从 SFT-10.2 的 143 字升到 268 字，creative 14/30。长篇仍弱（raw 长探针 583/259/496 字；Q&A 198/675/756 字），且 10 条 creative 里有 3 条不足 120 字。
- **V22 MoE** 是 4 专家同基座原型：共享 SFT-10.2 的 attention/embedding/norm；专家 MLP 来自 SFT-10.2、V5 clean、V21 code/tool 和 V21 story；top-2 路由；总参数 4.49B（每 token 激活 2 个专家）。初始 router 610 = 335，gate 训练 3,000 步后 = **341**。但它仍丢失专项能力：HardBench 27/90（V21 code/tool 33），故事 creative 182 字（V21 story 268）。top-1 推理诊断也没有帮助（HardBench 27/90；creative 156 字）。**它是一个略强的通用混合体，不是专家能力叠加。** router 训练让 code/tool 更偏向专家 2、story 更偏向专家 3，但专家 3 也被大量用于 general，专家 1（V5 clean）始终偏弱。详见 [V21 专项臂](v21-expert-arms-20261227.md) · [V21 故事样例](v21-story-examples-20261227.md) · [V22 MoE Phase 1](moe-v22-phase1-20261227.md)。

### V23 MLP-only 专家与 6 专家 MoE（内部，负结果）

- 从 SFT-10.2 出发训练两个 MLP-only 专家（attention/embedding/norm 冻结；990,904,320 / 1,513,627,776 参数可训练，84 个张量）：推理/算术（3000 步）与英语/翻译（2000 步），lr 4e-7。MLP 权重相对 L2 只变了 0.14%/0.16%，attention/embedding 变化为 0。610 **332 / 330**，HardBench v1 28/90 和 27/90，科目卷 24/76 和 25/76（基座 25/76）：没有出现专项能力。修正算术 holdout 判分器（原先把复述的输入数当成答案）后，推理专家 25/198、基座 27/198；见 [V23 专家报告](v23-expert-arms-20261227.md) 与 [V23 竖式补课报告](v23-vertical-lesson-20261227.md)。数据配比、质量门与对不可靠 Qwen-7B 教师分的审计见专家报告。
- 6 专家 MoE（V22 的 4 个专家 + 两个 V23 MLP-only 专家），随机 gate `N(0,0.02)`、`aux=0.02`、top-2、6000 步 router-only 训练：**610 335**（V22 341；在尺子噪声内），无死专家，负载接近均匀（固定样本 top-k 份额 e0–e5 = 0.178/0.133/0.122/0.254/0.155/0.158），有中等领域路由（code/tool→e2、story/creative→e3、reasoning→e4、English→e5）。1000 步低 lr 部分解冻联合微调（全部 attention + 最后 2 层 + router，0.797B 可训练）后 **610 339**（+4，噪声内）；HardBench/科目卷不变；修正提取器后 GSM8K-CN 21→18/300、算术 holdout 仍为 25/198。详见 [V23 6 专家 MoE 报告](moe-v23-6expert-20261227.md)。
- 竖式补课臂：从推理专家继续训练，数据 `scratch_vertical`（9,783 行、8 种运算、逐位进位/借位模板）+ 30% SFT-10.2 replay，MLP-only、lr 2e-6、1500 步。MLP 权重相对 L2 变化 0.343%，attention/embedding 仍冻结。它在训练覆盖范围内学会了竖式模板——算术 holdout 加法 **7/33**（补课前 1/33、基座 0/33）——但整体 610 **336**（+4，噪声）、算术 holdout **21/198**（补课前 ban=0 为 28/198）、HardBench 23/90（28）、GSM8K-CN 27/300（23）、科目卷 25/76（24）。4 位减法、2×3 乘法、4–5 位除法、混合多步与应用题不在训练覆盖内，所以只迁移了加法。详见 [V23 竖式补课报告](v23-vertical-lesson-20261227.md)。
- **V23b 推理复训（MLP-only、lr 2e-6、1500 步）** 检验两个假设：A 臂（原推理混合集）610 **339**、算术 holdout 30/198、HardBench 26/90、GSM8K-CN 19/300、科目卷 24/76；B 臂（另加新生成的 `scratch_vertical_v2` 桶——6,375 行，覆盖 4 位加减、2×3/3×3 乘、4–5 位带余除法、混合多步与应用题——占域内 22%、总 tokens 15.4%）610 **340**、算术 holdout 30/198、HardBench 26/90、**GSM8K-CN 30/300**、科目卷 26/76。MLP 相对 L2 为 0.264%/0.289%，attention/embedding 仍冻结。只提高 lr 没有拉起算术；扩大覆盖并混入只对应用题类略有益，多位数算术仍未提升。详见 [V23b 报告](v23b-reasoning-retrain-20261228.md)。
- **V23c（SFT-10.2 起、MLP + LoRA attention）**：28 层 attention 的 q/k/v/o 挂 rank-8 LoRA（alpha 16、lr 1e-4）+ MLP 全训（lr 2e-6），V23b 混合集 1500 步；可训练 994,258,944（MLP 990,904,320 + LoRA 3,354,624），23 分 42 秒，末 loss 1.2647。MLP 相对 L2 0.242%；**112 个 attention 张量变化**（embedding/norm 未变）。算术 holdout **40/198（20.2%）**——本线最好（base 27、V23b B 30、V23 推理 28）——但 610-v2 **313** vs base 319 / B 317 / V23 推理 314、HardBench 26/90（arith 7/30）、GSM8K-CN 27/300、科目卷 24/76：算术有信号，通用没有增益，reasoning/translation/english 有小幅交换。详见 [V23c 报告](v23c-lora-attn-probes-20261228.md)。
- **610-v2** 用 140 道全新通用能力题替换原 140 道专业 `domain` 题（`docs/bench/general140_v24.jsonl`：算术 30、逻辑 20、代码阅读 15、指令/格式 20、英语 8、翻译 7、安全 15、常识 25；610 = 610-core 470 + general140）。参考答案 140/140 通过 `judge_v5`，空/假答案通过 0，与训练/评测集零重合。610-v2：V24 from-base **325**、base **319**、V23b B 317、V23 推理 314、V23c 313。v1 与 v2 不可直接比较。详见 [610-v2 报告](board610-v2-20261228.md)。
- **V24（raw 233k base 全参 SFT）**：137,239 行 / 20.85M tokens（推理域 90,375 行 / 14.66M = 70.3% + 29.7% SFT-10.2 replay），5000 步 ≈ 0.98 epoch，lr 1e-6、warmup 150、78 分 22 秒，末 loss 1.5428。相对 raw base 权重：MLP 0.421%、attention 0.549%、embedding 2.708%（全部参数变化）。结果：610-v2 **325**（五臂最高）、算术 holdout **35/198**、HardBench 27/90（arith 8/30）、GSM8K-CN **34/300**（已测臂最高）、科目卷 26/76；仍是“略好于 base”，不是强专家，算术 holdout 低于 V23c 的 40；故事小卷 25 vs base 33（replay 排除了 e_creative 可能是原因）。详见 [V24 报告](v24-frombase-sft-20261228.md)。
- **V25（from-base 全参，算术加重 + 恢复 creative replay）**：86,357 行 / 11.25M tokens（算术桶 3.54M = 域内 45%，replay 30% 含 creative），3,300 步、51 分 57 秒，末 loss 1.3980。结果：610-v2 315、算术 holdout 34/198、HardBench 29/90、GSM 38/300（已测最高）、科目卷 25/76、v25 小卷 143/360（10 臂最高）。算术份额从总量 16.7% 提到 31.5% 但 holdout 没动（35→34）。[V25 报告](v25-frombase-sft-20261228.md)。
- **V26（from-base MLP + LoRA attention，数据同 V25）**：q/k/v/o 挂 rank-8 LoRA + MLP 全训，3,300 步、51 分 07 秒；相对 raw 权重：MLP 0.255%、attention 4.326%、embedding 0。结果：算术 36/198、610-v2 296、HardBench 24/90、GSM 19/300、科目卷 23/76、v26 小卷 211/600——from-base LoRA 不如全参 SFT。
- **V27 / V27-2x（算术+逻辑 = 总 token 80%）**：V27 92,598 行 / 7.66M tokens（1900 步、30 分钟）→ 算术 36/198、610-v2 320；**V27-2x**（数据翻倍：163,484 行 / 15.27M = 逻辑 80k + 新竖式 v3 12,750 行，replay 28% 全桶保留，3750 步、59 分钟）→ **算术 holdout 67/198（33.8%）**（+40 vs base、+27 vs V23c）——首个大幅专家信号——610-v2 310、HardBench 29/90、GSM 32/300、科目卷 23/76、v26 小卷 201/600（通用无涨、轻度遗忘：agent 38 vs base 48）；logic 小卷 27–28 没练出来（base 33，疑似训练/评测答案格式错位）。[V26–V28 报告](v26-v28-experts-and-probes-20261228.md)。
- **V28（英语+翻译 = 80%，79,320 行 / 3.66M，900 步）**：英语小卷 44/100（全场最高）、610 translation 27，但 610-v2 309、HardBench 20/90、GSM 26/300、科目卷 21/76；agent 33 vs base 48（−15）——目标科小幅有信号，通用掉得更多。
- **六套定向小卷 v26**（600 题、每科 100，`docs/bench/expert_probes_v26/`）：规则判分；v25 的 360 题是子集（10 个旧臂的 v26 子集分与 v25 文件完全一致）。14 臂基线（总/600）：V21 story 220、base 219、V25/V28 213、V26/V23c 211、V23 英语/V24 210、V23 推理 208、V23b A/B 202、V27-2x 201、V27 200、V21 code/tool 191。各科最高：arith 7（V27）、logic 33（base/V21 story）、english 44（V28）、codetool 41（V26/V21 code/tool）、story 56（V21 story）、safety 65（V27）。已知瑕疵：3 组重复（597 唯一）、6 道 logic 题与 general140 同题。
- **V26–V28 审计（2026-12-28）**：混合集与 summary 0 不符；SFT 配方 GO（loss mask / block-diagonal packing / tokenizer / seed 已验证）；logic 数据修复后 GO（truth 前提、conditional/syllogism 修题、题干级 exact/near 去重）。遗留：logic 8.78% 语法噪声、arith_25k 2 个同算式（ar3-080/085）、v26 3 组重复、训练裸题 vs 评测 `问：/答：` 包装、V27 的 80% 是 token 位置口径（答案 token 73.6%）。报告：[混合集](data-audit-mixes-20261228.md)、[SFT](data-audit-sft-20261228.md)、[logic](data-audit-logic-20261228.md)。002 清理约 173G 旧 checkpoint/语料（409G→236G 已用，`/root/_dl/cleanup_20261228.log`），当前约 250G 可用。
- **V29（Agent/工具调用 + 代码专家，from raw base，75,573 行 / 16.39M tokens，4000 步、63 分钟，末 loss 1.8528）**：domain 72.4%（codetool_v1 6.24M、code_exec_v11 3.22M、**DSH session 节选 1.48M / 2,520 行**……），replay 27.6%。结果：610-v2 **318** / agent（tool_125）**43**（base 48）/ code **8**（base 2）/ reasoning 39；HardBench 14/90；GSM 28/300；科目卷 **27/76**；probes_v26 **220/600**（codetool 41、safety 62）；算术 27/198；**61 题多步 Agent 探针 v2：22/61**（base 24、V5 clean 24、V23c 23、V21 story 23、V24–V27 20）——**Agent 专项没有赢 base**。探针 v1 的判分有“多 JSON 被贪婪正则拼坏”的 bug 和 2 处提示 bug（已修；见报告 §2.5）；610-v2 的判分本就容忍多 JSON。
- **MLP 移植的 MoE 诊断**：SFT-10.2 的 attention/embedding + **V29 MLP** → 610-v2 **329/610（全组最高）** / probes_v26 **231/600** / Agent 探针 24/61 → **V29 的 MLP 是可行的共享-attention MLP 专家候选**；**V27-2x MLP + SFT-10.2 → 算术 13/198**（全参 67/198）→ 算术能力不在 MLP 里。只复制了 84 个 MLP 张量；见报告 §2.6。
- **V30 6 专家 MLP-only MoE（top-2、SFT-10.2 共享 attention）失败**：610-v2 **308**（base 319）、GSM 20/300、reasoning 32、agent 44；router 向 V25 倾斜（top-2 26.4%），同族专家共选 lift 3–6×；MLP 快筛：V28 MLP 317（english 25 vs 26、translation 26 vs 27）、V24 MLP 318（knowledge 81 vs 89）、V5 clean MLP 307（knowledge 82 vs 89）→ 专项能力不在 MLP。**V31/V32 因此改回 raw base 全参（V27-2x 配方：~1 epoch、domain 72–76% / replay 24–28%）**：英语翻译、百科事实（已审计清理）、格式指令、逻辑推理（含代数/几何/单位换算）、更强的 Agent+代码 v2。若要合并专家，需要 LoRA-attention 专家或全参专家/权重融合，不再走 MLP-only。
- **V33/V34 英语臂（2026-12-29）**：[V33/V34 报告](v33-v34-english-20261229.md)。V33 翻译臂：TowerBlocks-MT 中英（18,987 条=其全部中英；全量 156,287 条是 10 个语向）+ WMT 多领域中英 7:3 → 25,345 行 / 1.34M token + replay 28%，1600 步；SFT 305 → DPO 311 → in-domain DPO2 313；translation 28→29→30/37（v5 规则）。**WMT23 留出集** COMET 0.558（base）→ 0.686（V31）→ 0.716（V33 SFT）→ 0.734（DPO）。**V34 英语补丁**为独立小臂（回译+通用英语，0.45M token、450 步）：299、english 26、probes english 43；**未达 28+**。
- **V35 代数/几何臂（2026-12-29）**：[V35/V36 报告](v35-v36-math-logic-20261229.md)。Chinese Reasoning v1 + math_extra（6.0M domain 中 64.2%/35.8%，replay 28%，2040 步）→ 309；**math_extra 18/198（base 27）**、arith 22/198、Chinese holdout 17/402 唯一题（4.2%）；数据审计：10,140 行=3,154 唯一题（几何 176、概率 98、逻辑 4）。**数学专家臂失败**，不要再放大模板化长答案 SFT。
- **V36 逻辑 RLVR（2026-12-29）**：[V35/V36 报告](v35-v36-math-logic-20261229.md)。SynLogic easy/hard + Enigmata → 5,047 题池（zh 2,999 / en 2,048）+ 970 验证；规则奖励（无 LLM judge；覆盖 SynLogic easy 27/27、hard 34/35、Enigmata 27/39 类；gold 自评 100%）。base 作 policy/ref，150 步 GRPO（8 prompts × G8 × max-new 256，micro-batch 2，lr 1e-6、KL 0.001）→ **610 281**（agent 30、english 16、safety 39、knowledge 78、reasoning 33）、probes **192**（logic **21**，base 33）、logic 300 题 **6/300=2.0% vs base 6/300=2.0%**；`used` 7/8→0–1/8、reward 0.222→0.409→~0.30 → **负结果**：通用退化 + 组内零方差停滞；短 RLVR 不是免费午餐。
- **四把尺子 / 语义审计（2026-12-29）**：[ruler decomposition](ruler-decomposition-20261229.md)、[semantic judge](semantic-judge-20261229.md)。610-v2 相对 v1 换了 **140 道 domain 知识题**（base 84/140）为 **140 道 general140**（base 69/140；65 推理 / 25 常识 / 20 格式 / 15 安全 / 8 英语 / 7 翻译），正好解释 base 334→319（旧 334 不可直接比）。同一批 610-v2：**规则 v5/v6** base 319/314；**hybrid 历史语义**（旧榜协议：规则 pass 保留、只重判规则 fail）base **341**、soup_all **357**、V29-MLP 352、soup_core 346、ties5 345、V32 340、V34 325、V35 330、V36 300；**独立历史 rubric 全题重判** base 233、V32/ties5 262、soup_all 254、V36 222；**独立严格 0/1 全题重判**（下界；部分对=0、截断）base **208**、V32 **243**、soup_all 230、V36 205。→ 208 不是旧榜语义分，也不代表退化；旧“语义重判”（246→277、468→541）是 hybrid 升级口径。general140 单独算（规则 v5）：base 69/140、V33-DPO 76 最高、soup_all 72、V32 64——总榜与通用子集不同向；窄数学/逻辑臂也没有转化（V31 逻辑+数学 v2 的 general140 算术仍 2/20）。140 题子集差异只作方向。规则 v5/v6 下 V31–V36 单臂未超过 base，但 V37 soup_all 337/333 已超过；hybrid 历史下 soup_all 357、V29-MLP 352、soup_core 346、ties5 345 高于 base 341，V32 340≈base；独立严格下 V32 243（+35）领先。以后规则 + hybrid（旧榜可比）+ 独立语义 + 专项四套并列。
- **V37 专家组合（2026-12-29）**：[V37 报告](v37-expert-combination-20261229.md)。新 1.5B 全参专家权重合并有效（与旧 250M/336M 结论相反）：**soup_all = 0.40 base + 0.12×[V31 知识/V31 格式/V32 Agent+代码/V33-DPO2/V34 英语补丁] → 规则 v5 337 / v6 333 / hybrid 历史 357 / 独立历史 254 / 独立严格 230**（规则/hybrid 新最高；base 319/314/341/233/208）；**soup_core = 0.50 base + 1/6×[知识/格式/Agent 代码] → 326/325/346/250/226**；**TIES v2（trim 0.2）→ 321/323/345/262/227**，规则/hybrid 下低于 soup。任务向量余弦全正 0.53–0.98（翻译/英语 0.976 近冗余），TIES 无多少符号冲突可治。切换 oracle 规则 367 / 严格独立 280（6 全参专家 358/267）。→ 单模型优先权重合并，多模型可做全参专家切换（需路由器）；LoRA-attention 专家非首选（V23c 313 < base 319、V26 296）。
- **judge_v6 审计（2026-12-29）**：[审计](judge-v6-audit-20261229.md)。`dist/judge_v6`（保留 v5）修 translation 关键词 bug（多词关键词、短答案宽容、别名/子序列）与 tool 参数解析（日期空白、数字精确比较）；37 臂重打：base 319→314、V29-MLP 329→326、V33-DPO2 313→313、V34 299→300；translation 下降（base 28→21、V31 29→27、V33 28→27、DPO 29→28、DPO2 30→29），agent +1–3。610 translation COMET-22：base 0.736 / V31 0.849 / V33 0.862 / DPO 0.863 / DPO2 0.871（非印尼 0.781→0.920）；**翻译主看 COMET/WMT23，610 关键词 translation 只作粗监控**。
- **V38 soup 与 V38_multitask SFT（2026-12-29）**：新主榜 610-v3（470 core + 均衡 general140_v25 140）上，V37 `soup_all` 仍是单模型最好：**350/610**（general140_v25 85/140；base 333 / 83）；ties5 337（90）、soup_core 339（80）、V32 337（82）、V28 322（87）、V33-DPO 320（85）、V33-DPO2 322（84）、V31 knowledge 325（82）、V31 fmt 330（80）、V34 309（81）。V38 soup：等权加 V28 344（82）、V28+DPO 342（82）、knowfmt 345（85）、TIES6_v28 340（general140 92 最高）、高 V32+V28 350（84）——没有一个超过 soup_all；两次等权加 V28 都掉分。**V38_multitask SFT**（30,000 行混合：knowledge/format/agent+code/translation/English 专家混合 + math/logic + 8,000 条 SFT-10.2 replay；从 SFT-10.2 起，lr 3e-7、1,200 步、seq 4096；末 loss 1.5364）已跑完，610-v3 规则 **313/610**（general140_v25 **77/140**：reasoning 9/35、knowledge 17/25、fmt 10/20、safety 13/20、english 10/20、translation 18/20），**低于 base 333 → 负结果**，不作 base/soup 候选。610-v3 现有规则 v5 + 14 臂语义判（见下方 610-v3 语义判条）；这里引用的 strict/hybrid 仍只在 610-v2 答卷上跑过（规则 base 319 / soup_all 337；hybrid 341 / 357；独立历史 233 / 254；独立严格 208 / 230、V32 243）。[general140_v25 报告](general140-balanced-v25-20261229.md)。**后续 V38 soup_v28_replace**（V37 soup_all 配方，用 V28 以同样 0.12 权重替换 V34：0.40 base + 0.12×[V31 知识、V31 格式、V32 Agent+代码、V33-DPO2、V28 英语]）在 **610-v3 得 351/610**（general140_v25 85/140：reasoning 12/35、knowledge 18/25、fmt 12/20、safety 17/20、english 10/20、translation 16/20）——比 soup_all 高 1 题，是规则口径当前最高的点估计；+1 题只作方向性，语义判（下方）未发现对 soup_all 的稳健优势。
- **MoE / 全参专家路由，离线（2026-12-29）**：[MoE/路由报告](moe-routing-20261229.md)。610-v3 规则 v5 上，8 个全参专家 + V37/V38 soup 的逐维 oracle **371**（逐题 449）对比最佳单体 351；但 TF-IDF + 逻辑回归任务路由器（5 折 CV 维度准确率 95.6%）只有 **346**；置信度回退在同一个 CV 上调 τ 才到 357。**嵌套 CV 5 个随机种子：354/360/344/341/360（均值 351.8）**——相对最佳 soup 没有稳定净收益，因此不部署 MoE 切换；全参专家切换作为离线负/中性结果保留。

- **610-v3 语义判（2026-12-29）**：[语义判报告](semantic-judge-610v3-20261229.md)。14 个臂在 610-v3 上用 v2 同一语义 rubric 重判。独立严格 0/1：**v28_replace 252**（base 219；V32 248；knowfmt 247；soup_all 245；ties6 245）；独立历史：**ties6_v28 274**、v28_replace 271、soup_all 270、base 243；hybrid 历史（旧榜可比）：**v28_replace 372**、soup_all 369、knowfmt 367、高 V32+V28 366、ties6 363、base 353。soup 高于 base 的方向在五把尺子上成立，但 v28_replace 对 soup_all 的 +1 规则题不稳健（规则 p=1.00；独立严格 +7、p=0.09）；不作显著性宣称。V32 在独立语义下仍是最强的 agent/code 腿（248 / 268）。

### V21 专项臂（内部）

- **V21 code/tool：** 从 V20 code/tool（raw 233k 谱系）初始化。数据 15,035 行 / 1.39M token 位置：50% 严格格式 arith/table/calc/tool/一行 Python，30% SFT-10.2 replay，20% 原 code/tool replay；剔除了 21 条与 HardBench v1 题面重合的生成行。2,000 步，batch 2 × 2048，lr 5e-7，warmup 100，no replacement；末 loss 1.5538。
- **V21 story：** 从 SFT-10.2 final 初始化。数据 15,022 行 / 4.36M 位置：70% 故事（5,186 行；长/中篇 fiction 约占故事 token 的 63%）+ 30% 通用/安全/agent replay。3,000 步，batch 1 × 4096，lr 3e-7，warmup 100，no replacement；末 loss 2.1617。

### V22 MoE Phase 1（内部）

- 4 个专家，共享 SFT-10.2 的 attention / embedding / norm；专家 MLP 来自 SFT-10.2、V5 clean、V21 code/tool 和 V21 story。
- top-2 路由，`norm_topk_prob=True`，aux loss 系数 0.01，gate 初始化为 `N(0, 0.02)`，总参数 4.49B。
- top-1 只作为推理诊断，从未作为训练配置：在 `norm_topk_prob=True` 下，唯一被选中专家的权重归一化为 1，gate 失去经专家权重回传的任务感知梯度。
- 仅训练 router：3,000 步，batch 4 × 2048，lr 1e-3，训练集 4M token 位置（general 35%、code/tool 25%、story 25%、creative 15%）。共享层和专家权重全部冻结，只训练 258,048 个 gate 参数。
- 初始 router 610 = 335；gate 训练后 = 341。结果、路由分析和负结果见 [V22 MoE 报告](moe-v22-phase1-20261227.md)。
