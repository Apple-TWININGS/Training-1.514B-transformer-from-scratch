# V39：三路全参专家（翻译+英语 / 数学+短 CoT / 工具+代码）—— 完成（无胜出臂）

日期：2026-12-30（内部实验，未发布；三臂与评测均已完成）

> 目标：不再做 MLP-only MoE 和 router 调参；按用户决定，用 full-parameter SFT 继续做“更专家”的专家：
> 翻译（含英语）、数学（含推理/短 CoT）、工具（含代码）。
> 每个臂都从该领域现有最强全参权重出发，换一份新的 72:28 domain:replay 混合集。
>
> **结论先行：三臂都没有超过各自的最佳初始化/已有专家。** mt_en 翻译 COMET 0.7192 < V33-DPO2 0.7385、英语 26/50；math_cot GSM 15/100、reasoning 31/82 有信号，但 arith 14/198、math_extra 19/198 退化；tool_code BFCL 66.25% 与 V32 持平、610-v3 335 < V32 337。详见 §5。**没有新的发布候选；保留负结果。** 另：UltraData IF arm 是本次唯一强正向（IFEval strict 6.67→14.0%，见 [IF 报告](ultradata-if-20261230.md)）。
>
> **口径修正（2026-12-30 用户指出）**：610 总分只作监控，**不能因专家训练后 610 总分下降就判死专家路线**；专家要看目标专项（WMT COMET / GSM·arith / BFCL / IFEval）与对应分维。V39 的失败判定来自目标指标退化，不是单靠 610。另外 610-v3 含 6 道印尼语题；用户明确只测英语，后续主榜改为 `v3en`（610 题，6 道替换为英语题）。判据审计见 [judge-audit-20261230.md](judge-audit-20261230.md)。

## 0. 起点与评测口径

| 臂 | 初始化 | 初始点已有主指标 | 本次新数据 |
|---|---|---|---|
| `v39_mt_en` | V33-DPO2 `reasoning_v33_mt_dpo2.pt` | WMT23 COMET **0.734**（base 0.558、V31 0.686、V33 SFT 0.716）；610-v2 translation 30/37 | 翻译 70% + 英语 30%（V34 English patch） |
| `v39_math_cot` | SFT-10.2 final | GSM8K-100 **11/100**（SFT-10.2 基线）；arith holdout 27/198；610-v2 reasoning 37/112 | UltraData Math think 45% + GSM8K 15% + 算术 25% + math_extra 15% |
| `v39_tool_code` | V32 Agent+Code `reasoning_v32_agent_code.pt` | BFCL-400 **265/400 = 66.25%**（V29 65.75%、V21 codetool 65.25%、v28_replace 61.25%、base 56.25%）；610-v2 code 9、agent 45 | V32 agent/code 70% + UltraData Code think 25% + 其他 agent 5% |

评测：所有臂 610-v3（规则 v5.6 口径）作监控；翻译臂加 WMT23 COMET-22、610 translation/english；数学臂加 GSM8K-100、arith holdout、math_extra holdout、610 reasoning；工具臂加 BFCL-400、610 agent/code。单 seed，不做显著性宣称；外部只用官方公开基准。

## 1. 数据（已构建，002）

构建脚本：`ops/sft/_build_v39_domain.py`（选择/合并 domain，目标 token share）→ `ops/sft/_build_v33_mix.py`（eval-screen + 28% replay）。

| 臂 | 行 / token（domain） | domain 内实际 token share | 完整 mix（含 replay） | 训练超参 |
|---|---:|---|---:|---|
| mt_en | 31,787 / 1.498M | translation_v33 70.1%、english_v34 29.9% | 36,839 / 2.081M；epoch≈2.36 @1200 | init V33-DPO2；1200 步；lr 3e-7；warmup 80 |
| math_cot | 41,579 / 4.372M | ultra_math_think 46.3%、gsm8k 15.4%、arith 25.7%、math_extra 12.5% | 56,372 / 6.073M；epoch≈1.01 @1500 | init SFT-10.2；1500 步；lr 5e-7；warmup 100 |
| tool_code | 16,579 / 5.002M | codetool 35%、dsh 12%、code_exec 18%、codetool_v2_strict 5%、ultra_code_think 25%、其他 5% | 33,300 / 6.915M；epoch≈0.95 @1600 | init V32；1600 步；lr 4e-7；warmup 100 |

统一：pack1 / batch1 / seq4096 / no-replacement / seed 1337；replay 取 SFT-10.2 混合集（排除 `e_ind_lang`），先做 610/probes/suite/general140/HardBench eval-screen。完整路径在远端 `/root/autodl-tmp/quality_new_experts/v39/`，逐项 summary 同目录。

### 1.1 UltraData think 子集（新增）

- `Math_think_part-001-of-250.jsonl`（10,000 行）：过滤退化后 **9,958 行 / 2.769M token**；Math think 子集进入 V39 math mix 的是 **7,331 行 / 2.025M token**（45% budget）。Math 子集含 \boxed/Answer 的短中 CoT，prompt+answer ≤4096。
- `Code_think_part-001-of-279.jsonl`（10,000 行）：过滤重复（3,331）、超长答案（155）、超 2048 答案 token（72）、退化（396）后 **6,046 行 / 6.278M token**；V39 tool_code 用其中 **1,167 行 / 1.25M token**（25% budget，按 token 选）。
- 过滤/评测污染筛查脚本：`ops/sft/_build_ultradata_if_subset.py --tag ...`（复用 IF 构建器）；训练集与 610/probes/HardBench/GSM8K/ASDiv/DeepMind/CMMLU/IFEval 做 exact+8-gram near 筛查。
- 这些 **只是短 CoT SFT 数据**，不是长 CoT/thinking 模式训练，也不是 RLVR。

## 2. Falcon H1R 7B：可借与不可借

来源：[TII/ATRC 发布](https://www.atrc.gov.ae/news/tii-launches-falcon-reasoning-best-7b-ai-model-globally-also-outperforms-larger-models)、[Falcon-H1R 技术报告](https://arxiv.org/abs/2601.02346)、[Falcon 博客](https://falcon-lm.github.io/blog/falcon-h1r-7b/)。

**它是 dense 7B 的 Falcon-H1 混合 Transformer–Mamba 模型，不是 MoE。** 没有 MoE router，也就没有 MoE load-balancing auxiliary loss 可以直接搬。

可借的：
1. **两阶段配方**：cold-start SFT（3.1M 样本、3 epoch、36K 上下文、最高 48K）→ GRPO RLVR；报告显示 SFT 贡献了大部分推理增益。→ 我们本轮只做短 CoT SFT；GRPO 先不碰（1.5B/单卡/4K/无 verifier pipeline，V36 已失败）。
2. **难度感知加权**：SFT 里难题按 1.25–1.75× 加权、简单题 0.5× 或剔除；RL 也先按 SFT 通过率筛难度。→ 我们暂时用数据本身（Math think 竞赛/应用题、Code think 竞赛题）作为“难度”，后续有独立 calibration 后再做 pass-rate 加权。
3. **数据验证与质量**：数学用 Math-Verify/LLM 验证，排除空推理、无最终答案、语法错误代码；单教师数据优于多教师混合；数学主导的 mixture 对代码/科学推理迁移更好。→ 我们做了去重、长度/退化过滤、eval-screen；没有教师混合。
4. **balanced DP token normalization**：Falcon 报告里的“balance”是数据并行下按全局有效 token 数归一化 loss，解决长短序列混训时各 rank 贡献不等；不是 MoE aux loss。报告称 AIME-25 有 4–10% 提升。→ 我们本轮单卡打包、按答案 token 计损；如果以后多卡训练，借鉴 global token normalization 至少比加 MoE aux 更对症。
5. **GRPO 细节**（记录供后续）：math-only 单阶段，G=16、T=0.85、max 48K、KL=0、entropy control=0、batch 128、lr 2e-6、零优势 prompt 用 backfill；但这是 256×H100 的配方，不是我们这一轮能复现的。

## 3. 负载均衡 aux loss：现在不需要

- V30 已经用 **aux 0.02**、top-2、6 专家；结果没有死专家，route CV 0.281、max/min 2.0；307/308 的问题不是负载塌缩。
- V31a 不用 aux、只训 gate + residual gate，route share 仍有 e0 27.5%、e2 28.6%、e3 22.1%、e4 14.6%、e5 7.2%（anchor e1 always-on），没有死路由；325<330 的根因是 MLP-only 专家缺少 attention 能力。
- 本轮三个 V39 臂都是**全参 dense SFT**，没有 router，因此没有可加的 load-balancing 项；加 aux 只会干扰 LM loss。
- 只有在以后训练“可训练 router 的真 MoE”时才考虑：轻量 aux（如 Switch 式 0.001–0.02）+ router z-loss，或 DeepSeek-V3 式 aux-free bias 动态平衡；同时监控 route entropy / max-min load。但它不能替代专家能力，也不能修 V30/V31 的 attention 缺口。

## 4. 当前状态

- UltraData IF 消融：基线 SFT-10.2 external small 已完成（CMMLU 20.0%、IFEval strict 6.0%、loose 8.67%、GSM8K-100 11/100）；control 训练完成、external small 已完成（CMMLU **18.67%**、IFEval strict **6.67%**、loose 8.67%、GSM100 **9/100**）；arm 训练/评测进行中。
- 610-v3 对照：SFT-10.2 基线 **333/610**（agent 48、code 2、creative 13、english 31、eq 16、fmt 20、halluc 2、knowledge 83、reasoning 28、safety 50、translation 40）；IF control **326/610**（agent 46、code 4、creative 14、english 30、eq 16、fmt 19、halluc 2、knowledge 84、reasoning 28、safety 45、translation 38）。control 相对 base 少 7 题（safety −5、translation −2、agent −2、english −1、fmt −1；code +2、creative +1、knowledge +1）。因此 IF arm 必须同时看 external small、610-v3 与 610 分维，不能只看 IFEval。
- IF arm 已出 610-v3：**327/610**（control 326、base 333；arm 相对 control +1，仍低于 base −6）。external small（含 IFEval）仍在跑；等结果后再判断 UltraData IF 是否带来 IFEval 增量。
- V39 队列已启动（`/root/repo/ops/eval/_v39_fullparam_experts_queue.sh`，日志 `/root/_dl/v39_experts_queue.log`），在 IF 队列结束后自动开始 mt_en → math_cot → tool_code。
- 所有 V39 结果尚未出；等结果后补本文件 §5 与 HANDOFF。不要提前写“更强”。

## 5. 结果

### 5.1 `v39_mt_en`（翻译+英语）—— 负结果

- 训练：init V33-DPO2；1200 步；2.081M token mix（translation_v33 + english_v34 + 28% replay）；末 loss **1.9345**；01:22:12→01:41:39（约 19.5 分钟）；2,156 答案 tok/s。
- 数据侧答案 token 份额：translation_v33 44.9%、english_v34 13.0%，其余为 replay。
- **610-v3：317/610**（base 333、IF control 326、V33-DPO2 未跑 v3；v2 为 313）。分维：agent 35、code 4、creative 14、english **26**/50、eq 16、fmt 15、halluc 2、knowledge 85、reasoning 26、safety 54、translation **40**/50。相对 base：agent −13、english −5、fmt −5、reasoning −2，safety +4、knowledge +2、code +2、creative +1；translation 与 base 持平、高于 control 38。
- **WMT23（200 句，同次评测）**：`v39_mt_en` COMET **0.7192** vs `V33-DPO2` **0.7385**（−0.0193）；en2zh 0.7459 vs 0.7636、zh2en 0.6925 vs 0.7134；chrF/BLEU 两向都下降。**翻译没有更强，反而退步。**
- 英语没有起来：610 english **26**/50，低于 base 31、control 30、IF arm 30；probes 没跑（本轮目标以 610 english 为准）。
- 结论：**“从 DPO2 再混 30% 英语 + replay 做 1200 步”这一配方失败**。它同时做了两件互相拉扯的事：英语数据把翻译最优权重拉离；英语 13% answer token 又不足以补英语。纯翻译专家和纯英语专家本来就该分开（V33/V34 已显示）；「含英语」如果要做，更合理是分别训两个专家再由路由器选，或者重做配比（英语占比、数据质量、步数/学习率）并单开一个臂。当前结果按负结果保留；不宣称 COMET 差 0.019 统计显著（200 句小卷）。

### 5.2 `v39_math_cot`（数学+短 CoT）—— 部分正向、专项失败

- 训练：init SFT-10.2；1500 步；6.073M token mix；末 loss **1.0533**；01:51:45→02:15:51（约 24 分钟）、3,019 答案 tok/s。数据答案 token 份额：ultradata_math_think 36.4%、arith 20.5%、gsm8k 9.2%、replay 约 29%、math_extra 3.9%。
- **610-v3：324/610**（base 333、IF control 326）。分维：agent 49、code 3、creative 16、english 25、eq 16、fmt 21、halluc 3、knowledge **79**、reasoning **31**/82、safety 46、translation 35。相对 base：**reasoning +3**（28→31）、agent +1、creative +3、fmt +1、code +1、halluc +1；knowledge −4、safety −4、translation −5、english −6。总分 −9。
- **GSM8K-100：15/100**（base 11、control 9、IF arm 15）→ 正向，但只有 100 题的等大点估计，不称显著。
- **arith holdout：14/198**（base 27、V27-2x 67）→ 比 base 少 13 题；add 0/33、sub 0/33、mul 1/33、div 0/33、multi 0/33、word 13/33。抽检 1428 vs 12110、5611 vs 7161 等是**实际算错**（竖式进位/位数），不是纯抽取格式问题。
- **math_extra holdout：19/198**（base 27）→ 代数 eval 0/22、linear 2/22、system 1/22、几何 angle 1/22、area 7/22、volume 8/22、单位 0/66。**代数/单位仍没救起来**。
- 结论：**短 CoT + GSM 有信号（GSM 15/100、610 reasoning +3），但“数学专家”没有成立**：算术/竖式和 math_extra 明显下降，通用面 knowledge/safety/translation 也回退。与 V35 的教训一致：长中文解题 + 大量合成数据并不能替代可验证短答/算术训练。当前这个臂更像“**GSM/CoT 推理臂**”，不是全面数学专家；本轮不继续加训，保留为负结果与 CoT 信号。

### 5.3 `v39_tool_code`（工具+代码）—— 首次训练失败，修复后重跑；未超过 V32

- 首次于 02:36:04 启动后立即退出、无 checkpoint：**不是模型/优化失败**。训练脚本用 `Path.read_text().splitlines()` 读取 JSONL；`v39_tool_code_mix.jsonl` 中有 9 个 **U+0085 (NEL)** 原始字符（来自 `codetool_v2_strict` / `ultradata_code_think` 等），`str.splitlines()` 把它们当换行，导致 JSON 行被截断（`JSONDecodeError: Unterminated string`）。二进制逐行 `json.loads` 看不出问题，所以最初校验漏掉。
- 修复：把 U+0085/U+2028/U+2029/U+000B/U+000C 等 Unicode 行分隔符在 domain/mix 的 prompt/answer 里归一化为 `\n`（备份 `.nel_bak`），验证 `read_text().splitlines()` 行数 = 33,300、全部 JSON 可解析；`_build_v39_domain.py` / `_build_v33_mix.py` 已补同样的清洗。02:43:38 用 `ops/eval/_v39_tool_code_resume.sh` 重跑。
- 重跑训练：init V32；1600 步；6.915M token mix；末 loss **1.8466**；02:43:38→03:09:21（约 25.7 分钟）；2,164 答案 tok/s。数据答案 token 份额：codetool_v1 24.6%、ultradata_code_think 19.8%、code_exec_v11 8.2%、replay 约 30%。
- **610-v3：335/610**（base 333、V32 **337**、IF control 326、mt_en 317、math_cot 324）。分维：agent 45、code **7**、creative 14、english **31**、eq 17、fmt 19、halluc 2、knowledge 81、reasoning **33**、safety 50、translation 36。**V32 同尺子为 337**（agent 45、code 9、creative 15、english 28、eq 15、fmt 20、halluc 3、knowledge 82、reasoning 32、safety 52、translation 36）；本臂相对 V32：english +3、eq +2、reasoning +1，但 code −2、safety −2、creative −1、knowledge −1、halluc −1、fmt −1，总分 −2。
- **BFCL-400：265/400 = 66.25%**，与 V32 **完全相同**（V29 65.75%、V21 codetool 65.25%、v28_replace 61.25%、base 56.25%）。
- 结论：**新配方没有超过 V32**；BFCL 持平、610 少 2 题，不能叫“更厉害的 agent/tool 专家”。它比 base 高 2 题（code +5、reasoning +5 抵消 agent/translation/knowledge 的下降），是一个可用的对照/稳定臂，但 V32 仍是工具+代码主候选。CoT 数据的增益没有体现在 BFCL 上。

### 5.4 V39 三臂汇总与结论

| 臂 | 初始化 | 610-v3 | 初始化对照 610-v3 | 目标主指标 | 结论 |
|---|---|---:|---:|---|---|
| mt_en | V33-DPO2 | 317 | V33-DPO2 v2 313（v3 未单独跑） | WMT23 COMET **0.7192** vs V33-DPO2 **0.7385** | **负**：翻译退步、英语 26/50 未起 |
| math_cot | SFT-10.2 | 324 | base 333 | GSM100 **15/100**（base 11）；arith **14/198**（base 27）；math_extra **19/198**（base 27） | **混合/专项失败**：CoT/GSM 有信号，算术/代数/单位没起来 |
| tool_code | V32 | 335 | V32 **337** | BFCL-400 **265/400 = 66.25%**（与 V32 相同） | **中性偏负**：BFCL 持平、610 −2；未超过 V32 |

**总判断**：这三个“从头换配方继续全参 SFT”的臂都没有跑赢各自已有的最佳专家。可用的正向信号只有：
1. UltraData IF arm 的 **IFEval strict 6.67%→14.0%**（另行报告，不是 V39）；
2. math_cot 的 **GSM8K-100 11→15** 与 610 reasoning **28→31**，但代价是算术/代数/单位与多粒度知识/安全/翻译下降；
3. tool_code 的 **BFCL 持平 66.25%**、610 高于 base 2 题，但不能替代 V32。

下一步如果继续：
- 翻译不要和英语混训；纯翻译应继续在 V33-DPO2 上做更小步的学习率/更多高质量平行语料 + 第二轮 COMET DPO，而不是混 30% 英语；
- 数学要回到可验证短答/竖式/算术 + 更强 math 数据；不能只靠长 CoT/竞赛题，且要单独控制 610 通用漂移；
- 工具/代码优先保住 V32；若要更强，需加新的工具调用数据/verifier 或 token-level attention 侧专家，而不是只加 Code think；
- 任何新臂都值得先跑“目标专项 + 610-v3 分维”双尺；避免只按 610 总分选。

### 5.5 产物与状态

- checkpoints：`/root/autodl-tmp/experts_v23/reasoning_v39_mt_en.pt`、`reasoning_v39_math_cot.pt`、`reasoning_v39_tool_code.pt`。
- 评测：`/root/autodl-tmp/eval/board/v39_*_610v3*`、`/root/autodl-tmp/eval/v39/`、`/root/autodl-tmp/eval/wmt23/v39_mt_en.jsonl`。
- 结果收集脚本：`ops/eval/_v39_collect_results.py`；修正后的 tool 重跑脚本：`ops/eval/_v39_tool_code_resume.sh`。
- 全部三臂与评测已完成（2026-12-30 03:23:52）；结果已下载本地 `.cache/v39_results/`。随后 002 SSH 端口 20639 不可达（主机仍可 ping 通），002 看起来已关机/停机；未能再登录执行命令。
