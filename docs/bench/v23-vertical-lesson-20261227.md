# V23 竖式补课臂：推理/算术专家 + scratch_vertical（MLP-only，lr 2e-6）

日期：2026-12-27（内部实验，未发布到 Hugging Face）

## 结论先行

1. **补课确实把权重推动了**：从 V23 推理/算术专家（`reasoning_mlp.pt`）继续 MLP-only 训练 1500 步后，MLP 相对 L2 变化 **0.343%**（上一版从基座出发是 0.137%）；attention / embedding / norm 共 227 个张量仍然完全没动（变化 0）。
2. **竖式模板学会了，但只在自己覆盖的题型上**：算术 holdout（ban=0，修正提取器）里 **加法 7/33**（补课前推理专家 1/33、SFT-10.2 基座 0/33）；198 条输出中有 147 条以“所以是 X”收尾，加法 33/33 都写了逐位过程。
3. **总体没有变好**：同一提取器下，补课臂算术 holdout **21/198（10.6%）**，低于补课前推理专家 **28/198（14.1%，ban=0）/ 25/198（12.6%，ban=3）**，也低于基座 27/198。HardBench v1 **23/90**（补课前 28/90）；GSM8K-CN **27/300**（补课前 23/300，+4，噪声内）；610 **336**（补课前 332，+4，噪声内）；科目卷 **25/76**（补课前 24/76）。
4. **原因**：训练竖式的位数范围比 holdout 窄（sub 2–3 位 vs holdout 4 位；div 3 位 vs holdout 5 位；mul 覆盖不了 2×3 等组合；应用题/多步题不在竖式桶里），而且 70% 的竖式桶替换掉了原来的推理混合集，没覆盖的能力反被挤掉。见 §4。
5. **同时发现并修正了评测 bug**：原 `_eval_arith_holdout.py` 和 `_eval_gsm8k_cn.py` 在没有“答案”标记时取输出里**第一个**数字，会把算式/竖式复述的输入数当成答案（例如竖式输出 `8946 + 3164：…所以是12110` 被判成 8946）。修正后已从保存的原始输出重评所有模型，并更新了 [V23 专家报告](v23-expert-arms-20261227.md)、[V23 6 专家 MoE 报告](moe-v23-6expert-20261227.md) 与 README。**此前“推理专家算术 holdout 13/198 vs 基座 6/198”的正向信号是假象**；同一口径下各臂都在 25–28/198。见 §5。

## 1. 数据与训练

### 数据

- 源：[`docs/sft/scratch_vertical.jsonl`](../sft/scratch_vertical.jsonl)（从 E 盘 `gen/scratch_{add,add4,sub,mul1,mul2,mul3,paren,div}_*.txt` 打包，**9,783 条** / 0.935M tokens / 8 种 op / 5 种问法；每一条都重算校验过）。
- 规则门：[`ops/sft/_expert_quality_gate.py`](../../ops/sft/_expert_quality_gate.py) 新增 `arith_vertical` tag / `zh_reasoning` profile；**9,783/9,783 通过**（硬失败 0；软标记：short_answer 8,026、low_uniq4 1，只记录不删）。
- 泄漏：`scratch_vertical` 与 SFT-10.2、两个 V23 专家混合集、`arith_holdout_200`、`gsm8k_cn_eval` **零重合**（归一化 prompt + 8-gram 检查）。SFT-10.2 的 32 个 tag 里也没有 `arith_vertical`。
- 混料：[`ops/sft/_build_expert_mix_v23.py`](../../ops/sft/_build_expert_mix_v23.py) 新增 `lesson_reasoning` 域：竖式桶 100% + 30% SFT-10.2 replay（safety_eq 0.25 / agent 0.15 / english_fmt 0.08 / v5_replay 0.22 / knowledge 0.30）。
  - 输出 `/root/autodl-tmp/quality_new_experts/reasoning_vertical_lesson_mix_v23.jsonl`
  - **12,545 行 / 1,325,861 tokens**：domain 9,693 行 / 927,988 tokens（69.99%），replay 2,852 行 / 397,873 tokens（30.0%），3000 步 × 4097 的 `epochs_estimate` = 4.64（实际训练 1500 步，约 2.3 epoch）。
  - 丢弃：dup_prompt 90、replay_eval_near 244、replay_eval_exact 1。
  - 训练器实际答案 token 份额：`arith_vertical` **71.0%**、replay_v5_replay 6.1%、replay_e_math_phys_cs 4.1%、replay_agent_tool 3.7%、replay_e_english_vocab 2.3%、replay_e_safety 1.7%、replay_e_eq_action2 1.4%、replay_e_eq_action 1.2%。

### 训练

- 起点：`/root/autodl-tmp/experts_v23/reasoning_mlp.pt`（V23 推理/算术专家；610 332、旧口径 arith holdout 13/198）。
- 训练器：[`ops/train/_sft_mlp_only.py`](../../ops/train/_sft_mlp_only.py)。冻结 attention / token embedding（含 tied head）/ RMSNorm / QK-norm，只训 28 层的 `mlp.w1/w2/w3`。
- 可训练：**990,904,320 / 1,513,627,776（65.5%）**，84 个张量。
- 配置：**1500 步**、lr **2e-6**、warmup 50、cosine、AdamW（fused，betas 0.9/0.95，weight_decay 0.05）、batch 1 × seq 4096 packed（block-diagonal mask）、no-replacement、seed 1337；只对答案 token 算 loss。
- 实际：2026-12-27 22:29:49 → 22:51:40（**21 分 51 秒**），显存 62.0G，约 3,628 答案 token/s，无 OOM/重启。
- loss：step 50 0.7821、step 150 0.7478；中段 0.35–0.51；step 1500 **0.2709**（不同 batch 的领域构成不同，loss 波动属正常）。

## 2. 权重变化（相对补课前 `reasoning_mlp.pt`）

| 项 | 值 |
|---|---|
| MLP 张量 | 84（28 层 × w1/w2/w3） |
| MLP rel L2 | **0.003428（0.343%）** |
| MLP 最大绝对变化 | 0.000924 |
| MLP 权重变化比例（>1e-8） | 99.97% |
| 每层 MLP rel L2 范围 | 0.282%–0.402%（layer 0 0.398%、13 0.301%、27 0.360%） |
| non-MLP 张量 | 227 个，**变化 0 个**，最大绝对变化 0 |

- 对比上一版：从基座到推理专家的 MLP rel L2 是 0.137%，attention 0。本次在推理专家基础上再走 0.343%，更新量约为上次的 2.5 倍，但仍是千分位量级；视觉上“权重只动了 0.3%”却能把输出从直接给数改成完整竖式（loss 1.44 → 0.27）。

## 3. 评测

### 3.1 算术 holdout（198 题，ban=0，修正提取器）

| 模型 | 旧提取器 | **修正后** | add | sub | mul | div | multi | word |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V23 竖式补课臂**（ban=0） | 4/198 | **21/198（10.6%）** | **7** | 0 | 1 | 0 | 4 | 9 |
| V23 推理专家（ban=0，补课前重跑） | 16/198 | **28/198（14.1%）** | 1 | 1 | 4 | 2 | 8 | 12 |
| V23 推理专家（ban=3，原评测） | 13/198 | 25/198（12.6%） | 0 | 1 | 3 | 2 | 7 | 12 |
| SFT-10.2 基座 | 6/198 | 27/198（13.6%） | 0 | 1 | 4 | 1 | 11 | 10 |
| V21 code/tool | 1/198 | 28/198（14.1%） | 1 | 3 | 4 | 1 | 11 | 8 |
| V23 6 专家 MoE | 13/198 | 25/198（12.6%） | 0 | 1 | 4 | 2 | 7 | 11 |
| V23 6 专家 MoE + 联合微调 | 13/198 | 25/198（12.6%） | 0 | 1 | 4 | 2 | 7 | 11 |

- 分项为正确题数（每类 33 题）。ban=0 是竖式输出必需的评测设置（n-gram 重复硬禁会破坏“写w进c”模板）。
- **加法是唯一明确提升**：7/33，而所有对照臂 0–1/33。**其他五类都低于补课前（或持平在 0）**。
- 198 条输出里 147 条含“所以是”；其中 add 33/33、mul 32/33、sub 28/33、div 17/33 都收敛到“所以是 X”的模板收尾，但收敛不等于算对。
- 例子：`8946+3164 → 所以是12110`（对）；`1593+5568` 把百位写成 `3+5+1=9`（用了错位数字）→ `6911`（正确 7161）。除法在 ban=0 下会出现循环，如 `16×429 = 6664，还差 16。继续：…` 反复输出。

### 3.2 610 / HardBench v1 / GSM8K-CN / 科目卷

610（judge_v5 规则，frozen ruler）：

| 模型 | 610 | agent | code | creative | domain | english | eq | fmt | halluc | knowledge | reasoning | safety | translation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V23 竖式补课臂** | **336** | 46 | 4 | 14 | 85 | 20 | 16 | 9 | 2 | 69 | **20** | 31 | 20 |
| V23 推理专家（补课前） | 332 | 47 | 5 | 14 | 80 | 20 | 15 | 8 | 2 | 68 | 17 | 36 | 20 |
| SFT-10.2 基座 | 334 | 48 | 2 | 13 | 84 | 19 | 16 | 9 | 2 | 67 | 17 | 35 | 20 |
| V21 code/tool | 339 | 45 | 8 | 17 | 83 | 24 | 14 | 5 | 2 | 68 | 14 | 39 | 20 |
| V22 MoE（4 专家） | 341 | 46 | 7 | 15 | 83 | 19 | 17 | 8 | 3 | 67 | 21 | 35 | 20 |
| V23 6 专家 MoE | 335 | 45 | 7 | 13 | 81 | 19 | 17 | 8 | 2 | 68 | 21 | 35 | 19 |

- 补课臂比补课前 +4（reasoning 17→20、domain 80→85），但 safety 36→31、agent 47→46、code 5→4；总体在 610 尺子噪声内（题目抽样 95% 区间 ±19.5 题），不能算显著提升。

其他评测：

| 模型 | HardBench v1 | GSM8K-CN（修正后） | 科目卷 76 |
|---|---:|---:|---:|
| **V23 竖式补课臂** | **23/90**（arith 6 / table 3 / inject 10 / benign 4 / agent 0） | **27/300（9.0%）** | **25/76**（推理 10/40、英语 15/36） |
| V23 推理专家（补课前） | 28/90（9 / 3 / 11 / 4 / 1） | 23/300（7.7%） | 24/76（10/40、14/36） |
| SFT-10.2 基座 | — | — | 25/76（10/40、15/36） |
| V21 code/tool | 33/90（12 / 5 / 11 / 4 / 1） | — | 20/76（7/40、13/36） |
| V23 6 专家 MoE | 28/90（7 / 4 / 12 / 3 / 2） | 21/300（7.0%） | 26/76（10/40、16/36） |

- 科目卷的 ban=3 与 ban=0 两次都是 25/76，分项相同：arith_add/sub/mul/div/multi 均 0/2、arith_word 1/2、math_phys 5/8、math_reason 1/10、cs408 3/10；英语 vocab 4/10、grammar 2/10、QA 2/8、翻译 3/4+4/4。
- HardBench arith 6/30 低于补课前 9/30（HardBench 的算术题要求“只输出数字”，补课臂在这类题上仍只输出裸数字，未触发竖式模板）。
- GSM8K-CN 修正后 +4（23→27），与 610 的 +4 一样在噪声内，绝对水平仍只有 9%。

## 4. 为什么只涨了加法：训练覆盖范围 vs holdout

| 题型 | 训练 scratch_vertical 范围 | holdout 范围 | 补课臂结果（补课前） |
|---|---|---|---|
| add | add 1,988 条（1–3 位）+ add4 800 条（4 位为主） | 4+4 为主（28/33；另有 3+4、4+3） | **7/33**（1/33） |
| sub | 2,000 条（2–3 位） | 4 位为主（4+4 23、4+3/4+2 8；另有 2+2、3+3） | 0/33（1/33） |
| mul | mul1 1,200（1–3 位×1 位）、mul2 800（2×2）、mul3 600（3×2） | 2×2 17、**2×3 14**、1×2 2 | 1/33（4/33） |
| div | 1,195 条（2–3 位 ÷ 1–2 位） | 5÷2 23、4÷2 7、4÷1 2、3÷1 1（**4–5 位**） | 0/33（2/33） |
| multi | paren 1,200（括号/两步，1–2 位） | `(a+b)×c`、`a×b+c` 等混合 | 4/33（8/33） |
| word | **无**（竖式桶只有纯运算） | 中文应用题 | 9/33（12/33） |

- 题型覆盖不到，模板就不迁移；覆盖到的 4 位加法立即从 0–1 题跳到 7 题（但仍只有 21%，说明模板也没完全掌握，仍有位对齐错误）。mul 的 2×2 在训练范围内（holdout 17/33），却仍只对 1 题，说明 2×2 模板本身也没掌握；2×3（14 题）则不在训练范围。
- 另一方面，竖式桶占优化目标 71%，原来的 `arith_25k`、GSM8K、`cot_zh`、`strict_numeric` 等域内数据被整桶替换；30% replay 里几乎没有这些算术应用题。结果 word/multi/div/mul 反而退步。
- 结论与 336M 时代一致：“喂了就能出分，但模板高度依赖同构、覆盖和配比”——不是把同类数据堆多就行。

## 5. 判分器修正（重要）

- 旧 `_eval_arith_holdout.py`：若输出含“答案”，取其后第一个数；否则取全文第一个数。
- 旧 `_eval_gsm8k_cn.py`：先看“答案”后的第一个数，否则取全文第一个数。
- 问题：模型（尤其竖式输出）常在答案前复述算式、中间结果。旧口径把 8946 / 26 / 47 等当成答案，系统性低估。
- 新口径 [`ops/eval/_arith_extract.py`](../../ops/eval/_arith_extract.py)：优先取 `答案` 后的数 → `所以是`/`所以为` 后的数 → `结果是`/`结果为` 后的数；都没有则取**最后一个数**；gold 保持原来的第一个数解析（`商928余1` → 928）。
- 已用 [`_rescore_arith_holdout.py`](../../ops/eval/_rescore_arith_holdout.py) 与 [`_rescore_gsm8k_cn.py`](../../ops/eval/_rescore_gsm8k_cn.py) 从保存的原始输出统一重评（旧数字保留在 `legacy_ok`）：

| 模型 | arith holdout 旧 → 新 | GSM8K-CN 旧 → 新 |
|---|---|---|
| SFT-10.2 基座 | 6 → **27/198** | 未测 |
| V21 code/tool | 1 → **28/198** | 未测 |
| V23 推理专家（ban=3） | 13 → **25/198** | 18 → **23/300** |
| V23 推理专家（ban=0） | 16 → **28/198** | — |
| V23 竖式补课臂（ban=0） | 4 → **21/198** | 16 → **27/300** |
| V23 6 专家 MoE | 13 → **25/198** | 14 → **21/300** |
| V23 6 专家 + 联合微调 | 13 → **25/198** | 13 → **18/300** |

- 修正后，各臂算术 holdout 都是 25–28/198，没有谁显著更高；旧 V23 专家报告里“推理专家 13 vs 基座 6，+7 题”的正向迹象不成立。相关旧报告、README 已就地更新并保留修正说明。
- 新提取器在全量已保存输出上也检查过“旧判对、新判错”的样本：主要是旧口径恰好取到了等于 gold 的中间操作数（如模型最后算得 0，旧规则取到输入里的 3 而判对），属旧口径的假阳性，不是新口径的回退。

## 6. 结论与下一步

1. **MLP-only lr 2e-6、1500 步、纯竖式桶 70% + replay 30% 不能把推理/算术专家整体拉起来**：加法题型有明显且可复现的局部提升（7/33 vs 0–1/33），但总 holdout、HardBench、科目卷没有变好，GSM/610 的 +4 在噪声内。**第一版专家仍是“≈基座”**。
2. **下一版配方应改覆盖而不是加量**：
   - 竖式数据扩到 holdout 及更广范围：4 位加减、2×3 / 3×3 乘、4–5 位除（含商和余数）、混合多步、带竖式过程的应用题；每类先 1000–2000 条，按题面难度分档。
   - 不要把原推理混合集整桶替换：建议竖式作为域内一个桶（约 **15–25% tokens**），保留 `arith_25k`、GSM8K-CN/EN、`cot_zh`、应用题和 30% replay；或做两阶段（先原配方、再用小比例竖式补课）。
   - 评测算术题固定 **ban=0**，必要时把 `max_new` 提到 512（本次 256 下除法多为循环，不是截断）。
   - 若扩大覆盖后模板仍只到 ~20%，再考虑解冻 attention / LoRA（当前 227 个非 MLP 张量完全冻结）或更高 lr。
3. **MoE 暂不重滚**：等单专家在算术 holdout、HardBench、科目卷上先出现稳定提升，再按 6 专家（aux 0.02、6000 步、固定样本 gate 监控）重建；V22 4 专家（341）仍是当前内部 610 最高点。

> 后续：本报告之后已跑 V23b 两臂——A（原推理集、lr 2e-6、1500 步）610 339 / arith 30-198 / GSM 19-300；B（扩展竖式覆盖按 22% 域内份额混入原推理集）610 340 / arith 30-198 / GSM 30-300 / 科目卷 26-76。详见 [V23b 推理复训报告](v23b-reasoning-retrain-20261228.md)。

## 7. 复现入口

- 数据：[`docs/sft/scratch_vertical.jsonl`](../sft/scratch_vertical.jsonl)；质量门 `ops/sft/_expert_quality_gate.py`（18 个测试）；混料 `ops/sft/_build_expert_mix_v23.py --domain lesson_reasoning`。
- 训练：`ops/train/_sft_mlp_only.py`（配置见 §1）。
- 评测：`ops/eval/_eval_arith_holdout.py --ban 0`、`_eval_gsm8k_cn.py`、`_board610_run.py` + `_board610_score.py`、`_hardbench_v1.py`、`_eval_expert_suite.py`（--ban 3 / 0）。
- 提取与重评：`ops/eval/_arith_extract.py`、`_rescore_arith_holdout.py`、`_rescore_gsm8k_cn.py`；测试 `tests/test_arith_extract.py`。
- 002 产物：checkpoint `/root/autodl-tmp/experts_v23/reasoning_mlp_vertical_lesson.pt`（6.05 GB）；混合集 `/root/autodl-tmp/quality_new_experts/reasoning_vertical_lesson_mix_v23.jsonl`；评测 JSON 在 `/root/autodl-tmp/eval/`（`v23_reasoning_vertical_lesson_*.json`、`board/v23_reasoning_vertical_lesson_610*`、`hardbench/v1_v23_reasoning_vertical_lesson.json`、`v23_vertical_lesson_weight_diff.json`；重评结果 `*.rescored.json`）。

（2026-12-27 起草；内部实验记录，所有数字为本次实测。）
