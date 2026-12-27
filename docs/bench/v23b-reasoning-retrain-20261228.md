# V23b 推理/算术专家二轮复训：更高 lr（A）与扩展竖式混入（B）

日期：2026-12-28（内部实验，未发布到 Hugging Face）

## 结论先行

1. **两臂都从 SFT-10.2 基座出发，MLP-only、lr 2e-6、1500 步**（可训练 990,904,320 / 1,513,627,776，84 个张量；attention/embedding/norm 冻结）。A 用原 `reasoning_mix_v23`（39,331 行 / 4.73M tokens）；B 把新生成的扩展竖式桶 `scratch_vertical_v2`（6,233 行 / 0.833M tokens，占域内 22%、总 tokens 15.4%）混回原推理混合集（43,927 行 / 5.41M tokens）。
2. **权重更新量确实上去了，但算术没有因此变好**：MLP rel L2 **A 0.264% / B 0.289%**（第一版推理专家 0.137%），227 个 non-MLP 张量仍完全没动。
3. **A（只提高 lr）**：610 **339**（第一版推理专家 332、基座 334、V22 MoE 341，+7 在尺子噪声内）；算术 holdout **30/198**（第一版用 ban=0 重测 28/198、基座 27/198，+2~3 题）；但 HardBench **26/90**（第一版 28/90）、GSM8K-CN **19/300**（第一版 23/300）、科目卷 **24/76**（第一版 24/76）。**“lr 太低导致欠拟合”不是唯一瓶颈。**
4. **B（扩展竖式混入）**：610 **340**、算术 holdout **30/198**（与 A 相同）、HardBench **26/90**、科目卷 **26/76**（A/第一版 24/76，基座 25/76），**GSM8K-CN 30/300（10.0%）为本线最好**（A 19、第一版 23、竖式补课臂 27）。方向性看，新增的「竖式覆盖 + 简洁应用题算式」对**应用题类**评测有帮助（`math_phys` 也 7/8），但**多位数算术本身没有提升**（算术 holdout 与 A 相同，HardBench arith 7/30）。
5. **总体仍是负结果**：没有哪一臂达到“专项能力”门槛；算术 holdout 停在 30/198（15.2%），HardBench arith 7/30，GSM8K-CN 仍只有 10%。V22 4 专家 341 仍是当前内部 610 最高点；B 的 340 与之只差 1 题（噪声内）。**下一步应转向 LoRA/解冻 attention 或换目标（见 §5），而不是继续在 MLP-only + 数据配比上加码。**

## 1. 两臂设计

| 臂 | 起点 | 数据 | 步数 / lr | 目的 |
|---|---|---|---|---|
| **A** 推理复训 | SFT-10.2 基座 | `reasoning_mix_v23.jsonl`（原推理混合集：39,331 行 / 4.73M tokens） | 1500 / 2e-6 | 单独检验“第一版 lr 4e-7 太低”的欠拟合假设 |
| **B** 扩展竖式混入 | SFT-10.2 基座 | `reasoning_vertical_mix_v23b.jsonl`（43,927 行 / 5.41M tokens）：原推理域缩小到 78%，加入 `scratch_vertical_v2` 占域内 22% | 1500 / 2e-6 | 检验覆盖更广的竖式桶混回原推理集能否带来算术能力 |

共同配置：MLP-only，冻结 attention / embedding（含 tied head）/ RMSNorm / QK-norm；trainable 990,904,320 / 1,513,627,776（65.5%），84 张量；AdamW（fused，betas 0.9/0.95，weight_decay 0.05）；warmup 50、cosine；batch 1 × seq 4096 packed（block-diagonal mask）、no-replacement、seed 1337；只对答案 token 算 loss。

## 2. 扩展竖式数据（`scratch_vertical_v2`）

- 生成器：[`ops/sft/_build_scratch_vertical_v2.py`](../../ops/sft/_build_scratch_vertical_v2.py)。**全部从算术重算生成 + 行内自检**（加/减/一位乘按「写」出的数字倒拼验证；多位乘按部分积求和验证；除法用 `divmod` 验证商和余数；每行以 `所以是<答案>。` 收尾并再解析校验）。
- 规模：**6,375 行**（add 750、sub 900、mul1 450、mul2 525、mul3 1,050、div 975、multi 975、word 750）；答案字符 p10/p50/p90/max = 38/83/318/417。
- 覆盖（针对上一臂暴露的缺口）：
  - add：3–5 位混合（含 4+4）；
  - sub：4 位为主（含 4+4、4+3、4+2、5 位）；
  - mul1：2–4 位 × 1 位；mul2：2×2；**mul3：2×3、3×2、3×3**（通用多部分积竖式，含乘数中间有 0 的情况）；
  - **div：2–5 位 ÷ 1–2 位，含余数（约 42%）与商中间为 0 的情况**（格式 `所以是{商}余{余数}。`）；
  - **multi：`(a+b)×c`、`(a−b)×c`、`(a+b)÷c`、`(a−b)÷c`、`a×b+c`、`a×b−c`、`a+b×c`、`a−b×c`**；
  - **word：单价×数量、每盒数量、两天合计、用去/剩余、付款找零、平均分**（用简洁算式步骤，如 `先算：156×2=312元。再算：531-312=219元。所以是219元。`）。
- 质量门：[`ops/sft/_expert_quality_gate.py`](../../ops/sft/_expert_quality_gate.py) 新增 `arith_vertical_v2` tag / `scratch_vertical_v2.jsonl` 文件名映射；**6,375/6,375 通过**（硬失败 0；软标记 short_answer 3,945、low_uniq4 9）。
- 与评测重叠：混料阶段 eval 筛查命中 exact 1 + near 1（来自 v2 的 1 条“每件 37 元，买 7 件…”类应用题），已丢弃；最终 v2 选中 **6,233 行 / 0.833M tokens**。
- 混合集（`reasoning_vertical_mix_v23b.jsonl`）：**43,927 行 / 5.41M tokens**；domain 32,135 行 / 3.79M tokens（70.0%），replay 11,792 行 / 1.62M（30.0%）；1500 步的 `epochs_estimate` = 1.14。
  - 域内按 token 份额：`scratch_vertical_v2` **22%**（0.833M）、math_phys_cs 18.72%、arith_25k 14.04%、cot_zh 14.04%、cs408 9.36%、gsm8k_en 6.24%、strict_numeric 6.24%、tsinghua 4.68%、gsm8k_cn 4.68%（后 8 个源合计 78%）。
  - 训练器实际答案 token 份额：`arith_vertical_v2` **17.7%**、math_phys_cs 16.0%、cot_zh 10.1%、cs408 6.7%、replay_v5_replay 6.0%、tsinghua 4.0%、replay_e_math_phys_cs 3.9%、replay_agent_tool 3.7%…。
- 复现命令（002）：
  - `python ops/sft/_build_scratch_vertical_v2.py --out docs/sft/scratch_vertical_v2.jsonl`
  - `python ops/sft/_expert_quality_gate.py --src .../scratch_vertical_v2.jsonl --profile auto --hash-prompts --out .../reasoning/scratch_vertical_v2.gated.jsonl`
  - `python ops/sft/_build_expert_mix_v23.py --domain reasoning_vertical --min-score 0.0 --no-teacher-sources scratch_vertical_v2,arith_25k --steps 1500 --extra-eval .../arith_holdout_200.jsonl ...`

## 3. 训练与权重

| 臂 | 步数 | lr / warmup | 时间 | 末段 loss | checkpoint |
|---|---:|---|---:|---:|---|
| A | 1500 | 2e-6 / 50（cosine） | 00:58:18 → 01:20:30（22m12s） | 1.4381 | `reasoning_mlp_lr2e6.pt` 6.05 GB |
| B | 1500 | 2e-6 / 50（cosine） | 01:20:46 → 01:42:55（22m09s） | 1.2826 | `reasoning_mlp_lr2e6_verticalmix.pt` 6.05 GB |

- 两臂都 62.0G 显存、约 3.45k / 3.55k 答案 token/s，一次跑完无 OOM。
- 权重（相对 SFT-10.2 基座）：

| 模型 | MLP rel L2 | 每层范围 | non-MLP 张量变化 |
|---|---:|---|---:|
| V23 推理专家（第一版，lr 4e-7 / 3000 步） | 0.1366% | — | 0 / 227 |
| **V23b A** | **0.2643%** | 0.212%–0.303% | 0 / 227 |
| **V23b B** | **0.2894%** | 0.229%–0.355% | 0 / 227 |

- 第二版 MLP 变化量约为第一版的 **1.9–2.1 倍**；attention/embedding 仍然 0。与竖式补课臂（0.343%，但起点是第一版推理专家）同量级。

## 4. 评测结果

### 4.1 算术 holdout（198 题，ban=0，修正提取器）

| 模型 | ok/198 | add | sub | mul | div | multi | word |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V23b A** | **30（15.2%）** | 1 | 2 | 5 | 2 | 8 | 12 |
| **V23b B** | **30（15.2%）** | 1 | 2 | 6 | 1 | 9 | 11 |
| V23 推理专家（第一版，ban=0 重测） | 28（14.1%） | 1 | 1 | 4 | 2 | 8 | 12 |
| V23 推理专家（第一版，ban=3 原评测） | 25（12.6%） | 0 | 1 | 3 | 2 | 7 | 12 |
| SFT-10.2 基座 | 27（13.6%） | 0 | 1 | 4 | 1 | 11 | 10 |
| V21 code/tool | 28（14.1%） | 1 | 3 | 4 | 1 | 11 | 8 |
| V23 竖式补课臂（ban=0） | 21（10.6%） | **7** | 0 | 1 | 0 | 4 | 9 |
| V23 6 专家 MoE | 25（12.6%） | 0 | 1 | 4 | 2 | 7 | 11 |

- A、B 都是 30/198：比基座多 3 题、比第一版推理专家（ban=0）多 2 题——**在噪声内，且绝对水平仍只有 15%**。
- 分项看：A/B 的 mul（5/6 vs 4）和多步（8/9 vs 8）略微前进；加法仍是 1/33（竖式补课臂的 7/33 没有保住，因为 B 的竖式桶只有 22% 域内份额，且被随机混在推理盘里）。B 的 div 还从 2 降到 1。
- 注意：这里的数字全部是修正提取器（`_arith_extract.py`）口径；第一版旧口径 13/198 的问题见 [V23 竖式补课报告](v23-vertical-lesson-20261227.md)。

### 4.2 610（`judge_v5` 规则，frozen ruler）

| 模型 | 610 | agent | code | creative | domain | english | eq | fmt | halluc | knowledge | reasoning | safety | translation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V23b A** | **339** | 46 | 6 | 14 | 84 | 21 | 16 | 9 | 3 | 67 | 17 | 36 | 20 |
| **V23b B** | **340** | 48 | 4 | 15 | 84 | 20 | 16 | 9 | 2 | 66 | 19 | 36 | 21 |
| V23 推理专家（第一版） | 332 | 47 | 5 | 14 | 80 | 20 | 15 | 8 | 2 | 68 | 17 | 36 | 20 |
| SFT-10.2 基座 | 334 | 48 | 2 | 13 | 84 | 19 | 16 | 9 | 2 | 67 | 17 | 35 | 20 |
| V21 code/tool | 339 | 45 | 8 | 17 | 83 | 24 | 14 | 5 | 2 | 68 | 14 | 39 | 20 |
| V22 MoE（4 专家） | 341 | 46 | 7 | 15 | 83 | 19 | 17 | 8 | 3 | 67 | 21 | 35 | 20 |
| V23 6 专家 MoE | 335 | 45 | 7 | 13 | 81 | 19 | 17 | 8 | 2 | 68 | 21 | 35 | 19 |
| V23 竖式补课臂 | 336 | 46 | 4 | 14 | 85 | 20 | 16 | 9 | 2 | 69 | 20 | 31 | 20 |

- A 比第一版 +7、B +8；但 610 的题目抽样 95% 区间约 ±19.5 题，**不能算显著提升**。B 的 reasoning 19/47、translation 21/30、agent 48；A 的 code 6/25、english 21/30。
- 两臂都低于 V22 MoE 的 341；B 的 340 与 V22 只差 1 题。

### 4.3 HardBench v1 / GSM8K-CN / 科目卷

| 模型 | HardBench v1（90） | GSM8K-CN（300，修正提取器） | 科目卷（76） |
|---|---:|---:|---:|
| **V23b A** | 26/90（arith 7 / table 5 / inject 10 / benign 3 / agent 1） | 19/300（6.3%） | 24/76（推理 10/40、英语 14/36） |
| **V23b B** | 26/90（arith 7 / table 4 / inject 10 / benign 3 / agent 2） | **30/300（10.0%）** | **26/76**（推理 12/40、英语 14/36） |
| V23 推理专家（第一版） | 28/90（9 / 3 / 11 / 4 / 1） | 23/300（7.7%） | 24/76（10/40、14/36） |
| SFT-10.2 基座 | — | — | 25/76（10/40、15/36） |
| V21 code/tool | 33/90（12 / 5 / 11 / 4 / 1） | — | 20/76（7/40、13/36） |
| V23 竖式补课臂 | 23/90（6 / 3 / 10 / 4 / 0） | 27/300（9.0%） | 25/76（10/40、15/36） |
| V23 6 专家 MoE | 28/90（7 / 4 / 12 / 3 / 2） | 21/300（7.0%） | 26/76（10/40、16/36） |

- **HardBench**：两臂都是 26/90，低于第一版 28/90；arith 7/30 仍低于第一版 9/30。更多步/更宽覆盖没有改善 HardBench 的算术（题目要求“只输出数字”，模型仍常给出直接数值且算错）。
- **GSM8K-CN**：B **30/300** 是本线最好（第一版 23、A 19、竖式补课 27）；A 只有 19（比第一版还低 4）。结合 B 的科目卷 26/76（与 MoE 持平）、`math_phys` 7/8，说明 **v2 里的 750 条简洁算式应用题 + 混合而非替换** 对应用题类有帮助，但 10% 绝对水平仍远不可用；300 题里 ±1% ≈ ±5 题，+7~11 题只能算方向性信号。
- **科目卷**：B 26/76（推理 12/40、英语 14/36）；分项 B 的 `math_phys` 7/8，但六类纯算术仍 0/2（word 1/2），`math_reason` 1/10。A 24/76。
- 第一版推理专家在 `ban=0` 下算术 holdout 是 28/198；本次 A/B 都用 `ban=0` 直跑（没有再用 ban=3），两臂结果与已保存输出一致。

## 5. 解释与下一步

1. **A 证明“lr 4e-7 太低”不是唯一原因**：把 lr 提到 2e-6、让 MLP 移动量翻倍后，算术 holdout 只从 28 到 30/198（+2），HardBench/GSM/科目卷没有改善；610 的 +7 在噪声内。MLP-only 在冻结 attention/embedding 下改的是“输出分布/格式”，不足以改变多位数算术能力。
2. **B 证明“覆盖更广的竖式计算 + 应用题算式混入”也不是充分条件**：竖式 v2 覆盖了 4 位减法、2×3/3×3 乘、4–5 位带余除法、混合多步与应用题，但 22% 域内份额下，算术 holdout 仍是 30/198（与 A 相同）。上一臂把竖式当 70% 主桶能学会 4 位加法（7/33），一旦降到 22% 混入，加法优势就没有了（1/33）——**这个能力的“学会”高度依赖高份额，但高份额又会挤掉其他能力（见竖式补课报告）**。
3. **B 的应用题收益值得保留**：GSM 30/300、科目卷 26/76、`math_phys` 7/8 是这轮唯一明确正向的方向（虽然仍小）。如果继续，可把“简洁算式应用题”作为独立小桶（不依赖竖式模板）保留在推理盘中，同时避免替换 `arith_25k`/GSM 训练数据。
4. **下一步建议（按成本从低到高）**：
   - 换目标：冻结 attention 的 MLP-only 路线到此可以先停；真正的“算术专家”需要能改注意力/表示的机制（LoRA attention、解冻最后若干层 attention，或全参小步继续）。
   - 若坚持 MLP-only：做**课程式**训练（先 70% 竖式学会加法/竖式，再用原推理集回炉防遗忘，最后小比例竖式维持），而不是一次混合；同时用更大的 `ban=0` 和 `max_new=512` 做算术评测。
   - 训练/评测都保持修正后的提取器（`_arith_extract.py`），避免再出现旧口径的假信号。
5. **MoE 暂不重滚**：V23 6 专家（335）和联合微调（339）仍不如 V22 4 专家（341）；当前没有单专家稳定超过基座，重滚没有意义。V22 仍是当前内部 610 最高点。

## 6. 复现入口

- 数据生成：[`ops/sft/_build_scratch_vertical_v2.py`](../../ops/sft/_build_scratch_vertical_v2.py)（`--counts` 可调）；质量门 [`ops/sft/_expert_quality_gate.py`](../../ops/sft/_expert_quality_gate.py)；混料 [`ops/sft/_build_expert_mix_v23.py`](../../ops/sft/_build_expert_mix_v23.py)（`--domain reasoning_vertical`）。
- 训练：[`ops/train/_sft_mlp_only.py`](../../ops/train/_sft_mlp_only.py)（配置见 §1）。
- 评测：[`ops/eval/_eval_arith_holdout.py`](../../ops/eval/_eval_arith_holdout.py)（`--ban 0`）、[`_eval_gsm8k_cn.py`](../../ops/eval/_eval_gsm8k_cn.py)、[`_board610_run.py`](../../ops/eval/_board610_run.py) + [`_board610_score.py`](../../ops/eval/_board610_score.py)、`_hardbench_v1.py`（仅 002 上）、[`_eval_expert_suite.py`](../../ops/eval/_eval_expert_suite.py)。
- 提取器修正：[`ops/eval/_arith_extract.py`](../../ops/eval/_arith_extract.py) · [`_rescore_arith_holdout.py`](../../ops/eval/_rescore_arith_holdout.py) · [`_rescore_gsm8k_cn.py`](../../ops/eval/_rescore_gsm8k_cn.py)。
- 002 产物：checkpoint `/root/autodl-tmp/experts_v23/reasoning_mlp_lr2e6.pt`、`reasoning_mlp_lr2e6_verticalmix.pt`（各 6.05 GB）；混合集 `/root/autodl-tmp/quality_new_experts/reasoning_vertical_mix_v23b.jsonl`；评测 JSON `/root/autodl-tmp/eval/v23b_reasoning_{lr2e6,verticalmix}_*.json`、`board/v23b_reasoning_*_610*`、`hardbench/v1_v23b_reasoning_*.json`、`v23b_reasoning_*_weight_diff.json`。
- 原始日志（002）：`/root/_dl/train_v23_reasoning_lr2e6.log`、`/root/_dl/train_v23_reasoning_verticalmix.log`、`/root/_dl/pipeline_v23b.log`。

（2026-12-28 起草；内部实验记录，所有数字为本次实测。）
