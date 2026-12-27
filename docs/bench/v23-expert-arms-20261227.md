# V23 MLP-only 同基座专家（推理/算术、英语/翻译）

日期：2026-12-27（内部实验，未发布到 Hugging Face）

## 结论先行

- **两个 MLP-only 专家都没有形成可用的专项能力。** 推理/算术专家 610 = **332**（SFT-10.2 基座 334、V21 code/tool 339、V22 MoE 341）；英语/翻译专家 610 = **330**。
- 目标维度也没有提升：推理专家 610 reasoning **17/47**（基座 17、V22 21）；英语专家 610 english **19/30**、translation **18/30**（基座 19/20）。
- 直接原因：**权重几乎没动**。推理专家相对基座的 MLP 权重相对 L2 变化只有 **0.14%**，英语专家 **0.16%**；attention / embedding / norm 均为 0（冻结正确）。科目卷里推理专家 **42/76 题输出与基座逐字相同**。
- 对照：V21 story（同基座、全参、lr 3e-7、3000 步）的 MLP 变化更小（0.085%），但 attention 0.124% + embedding 0.60%，故事行为确实改变。**冻结 attention/embedding 的 MLP-only 配方在 lr 4e-7 下不足以把通用基座变成专项专家。**
- **算术 holdout 的旧数字有提取器 bug（已修正）。** 旧提取器取输出里第一个数字，会把算式/竖式里复述的输入数当成答案。修正后从已保存原始输出统一重评：推理专家 **25/198（ban=3）/ 28/198（ban=0）**，SFT-10.2 基座 **27/198**，V21 code/tool **28/198**，V23 6 专家 MoE **25/198**——所有臂都在 ~14%，原先“13 vs 6”的正向信号是假象。详见 [V23 竖式补课报告](v23-vertical-lesson-20261227.md)。
- 第一版专家已按计划用于 6 专家 MoE（aux 0.02、6000 步）做对照；MoE 结果见 [6 专家 MoE 报告](moe-v23-6expert-20261227.md)。**下一轮应改配方后重训专家**（见最后一节）。

## 方法（按用户确认的顺序）

共享 backbone：SFT-10.2 final（`ckpt_sft_v102_full.pt`，raw 233k 起步）。

每个专家：冻结 attention / token embedding（含 tied head）/ RMSNorm / QK-norm，只训练每层 SwiGLU 的 `blocks.*.mlp.w1/w2/w3.weight`。

- 可训练参数：**990,904,320 / 1,513,627,776（65.5%）**，共 84 个张量（28 层 × w1/w2/w3）；训练器内断言张量数与参数量。
- 优化器：AdamW（fused, betas 0.9/0.95, weight_decay 0.05），**lr 4e-7**，warmup 100，cosine 衰减。
- 数据：batch 1 × seq 4096 packed（block-diagonal attention mask），no-replacement，seed 1337；只对答案 token 算 loss。
- 保存：完整 fp32 model-only `.pt`（`meta.train_scope.kind = mlp_only`）。

训练器：[`ops/train/_sft_mlp_only.py`](../../ops/train/_sft_mlp_only.py)。CPU 2 步 smoke 通过（6.05 GB checkpoint），才启动正式训练。

## 数据来源与质量门

### 来源（全部为 API 生成/整理的数据）

推理/算术：

| 源 | 行数 | 说明 |
|---|---:|---|
| `math_phys_cs` | 23,383 | 数学/物理/CS 概念问答 |
| `cot_zh` | 13,133 | 中文多步推理 |
| `cs408` | 5,000 | 计算机 408 考题风格 |
| `tsinghua` | 6,543 | 清华/CS 校园与课程问答 |
| `gsm8k_cn_train` | 1,500 | GSM8K 中文训练集 |
| `sft7_gsm8k`（tag=`gsm8k_train`） | 7,473 | GSM8K 英文训练集（去掉 2,500 条 v5_replay 行） |
| `expert_codetool_v2`（strict） | 5,988 | `hard_arith_strict` 3,988 + `hard_table_strict` 2,000 |
| `sft_arith_25k`（E 盘） | 25,000 | 逐步算术：add/sub/mul/multi/div/word；24,447 个唯一 prompt |

英语/翻译：

| 源 | 行数 |
|---|---:|
| `translation` | 4,000 |
| `english_vocab` | 3,000 |
| `english_grammar` | 2,000 |
| `english_qa` | 1,500 |

关于 E 盘与 002 的 API 数据盘点：

- `E:\backup_api_gen`（56 个 JSONL）是 11 月 14 日 API 数据全量备份；数学/推理/英语这 8 个源与 002 `e_api` 行数完全一致（重复）。
- 新增且不重复的是 `E:\corpus_local\小模型语料\out\sft_arith_25k.jsonl`：与 SFT-10.2、现有 11 个源 0 重合；已并入推理专家。配套 `arith_holdout_200.jsonl`（有效 198 题）只做评测；训练集与它有 8 条 prompt 重合，已作为泄漏筛查排除，最终混合集 0 重合（也检查了近似重合）。
- 002 的 `arith_pack700.jsonl` 与 SFT-10.2 有 714 次 prompt 命中（基座已有重复），不加入。
- 002 `hf_extra/api_extra.jsonl`（60,001）、`bio_extra`（5,000）、`biology_api`（2,500）、`openqa50k`（50,000）是知识/通用对话；`E:\backup_api_gen` 的 knowledge/cpa/finance_tax/tool_* 也一样。它们与当前两个专家（推理/算术、英语/翻译）不同域，保留给以后的知识专家 / agent 专家；`E:\corpus_local\小模型语料\out\sft_tool_json.jsonl` 留给以后 agent/tool 专家。
- 我们的 `expert_suite` 曾发现 5 条英语问答题与 `english_qa` 训练数据重复，全部替换；最终 76 题与所有训练数据零重合。

### Stage-1 确定性规则门

脚本：[`ops/sft/_expert_quality_gate.py`](../../ops/sft/_expert_quality_gate.py)；7 个领域 profile（`zh_reasoning` / `gsm8k_zh` / `gsm8k_en` / `hard_numeric` / `translation` / `english_explain` / `english_qa`）+ 逐源阈值。

- 硬失败：空 prompt/answer、乱码/控制字符、重复字符长串、答案=题面/题面泄漏、拒答、占位符残留、过短/过长、`hard_numeric` 非纯数字、翻译方向语言不符、英文 QA 出现中文等。
- 软标记：短答案、截断结尾、重复块、低 4-gram 唯一率、模板残留、语言比例偏弱等；只影响 `rule_score`，不删数据。
- 结果：**98,520 行输入 → 26 行 hard fail → 98,494 行通过（99.97%）**。26 行 = reasoning 25（math 9、cot 2、gsm8k_en 14）+ english 1（english_qa 1）。
- 输入中已有重复：推理 1,943 个重复 prompt（含 arith_25k 内部 553 个），英语 556 个；在混料阶段做全局 prompt 去重。
- 回归测试：[`tests/test_expert_quality_gate.py`](../../tests/test_expert_quality_gate.py)（17 条通过）。

### Stage-2 教师打分（Qwen2.5-7B-Instruct）与审计结论

脚本：[`ops/sft/_expert_teacher_score.py`](../../ops/sft/_expert_teacher_score.py)。

- 7B 教师为本地下载（ModelScope 镜像，15 GB，bf16）；logit 模式：一次前向读取 0–5 六个数字 token 的概率，期望分 `teacher_score`、argmax。
- 评分对象：原 11 个源的 73,494 条通过规则门的行（`sft_arith_25k` 新源未打分，因为**不需要用它过滤**）。
- 教师分分布（期望分均值）：english_grammar 3.94、english_qa 4.13、english_vocab 4.23、translation 4.28、cot_zh 4.69、cs408 4.22、gsm8k_cn 4.37、gsm8k_en 4.35、math_phys_cs 4.71、strict_numeric 4.32、tsinghua 4.18。总体 argmax 0–2 约 1.5%，3 约 3.3%，4–5 约 95%。
- **审计发现：绝对分不可靠。** 人工抽查（低分 + 高分样本）：
  - `strict_numeric`：606 条 <3 分；抽 14 条最低分，**全部算对**（如 231−20=211、18×3+32×31=1046、鸡兔同笼 4 只鸡），教师却以 p≈0.999 给 0 分。教师似乎只能验证自己算得出的简单题，难题被当成错题。
  - `translation`：低分里既有真正的错配（API 404 句子被答成合同条款，0.0003），也有多条正确译文被压到 2.0–2.8。
  - `english_grammar`：低分里有“把正确句标成误例”的自相矛盾答案（真实缺陷），也有完全正确的讲解得 1.8–2.3。
  - 因此按用户决定，**本轮没有用 Qwen 教师分做硬过滤**；混料脚本用 `--min-score 0`，教师分只作为记录/诊断。DS flash1214 教师打分待训练/评测跑通后接入。
- 这说明“质量分类器”必须按数据形态校准，不能直接一刀切；本轮质量门实际生效的是确定性规则 + 去重 + 泄漏筛查。

### 混料

脚本：[`ops/sft/_build_expert_mix_v23.py`](../../ops/sft/_build_expert_mix_v23.py)；30% SFT-10.2 replay（`sft_v20/sft10_2_full_mix_v1.jsonl`，5 组：safety_eq / agent / english_fmt / v5_replay / knowledge，排除 e_creative 与 e_creative_boost）。评测泄漏筛查覆盖 610 板、HardBench v0/v1、GSM8K-CN/EN eval、`arith_holdout_200`；prompt 归一化后做 exact + 8-gram containment（≥0.90）筛查，域内和 replay 都筛。

**推理/算术混合集**（`reasoning_mix_v23.jsonl`）：

- 39,331 行 / 4,728,726 tokens；domain 29,033 行 / 3,309,958 tokens（70.0%），replay 10,298 行 / 1,418,768 tokens（30.0%）；3000 步 × 4097 ≈ 2.6 epochs。
- 域内目标份额（按 token）/ 实际选中：

| 源 | 目标 share | 行数 | tokens | 教师阈值 |
|---|---:|---:|---:|---:|
| math_phys_cs | 24% | 2,788 | 0.794M | 0（不使用） |
| cot_zh | 18% | 2,868 | 0.596M | 0 |
| cs408 | 12% | 1,784 | 0.397M | 0 |
| tsinghua | 6% | 1,033 | 0.199M | 0 |
| gsm8k_cn | 6% | 1,500 | 0.199M | 0 |
| gsm8k_en | 8% | 1,948 | 0.265M | 0 |
| strict_numeric | 8% | 5,141 | 0.265M | 0 |
| arith_25k | 18% | 11,971 | 0.596M | 无教师分 |

- replay 组 tokens：safety_eq 0.355M、agent 0.213M、english_fmt 0.113M、v5_replay 0.312M、knowledge 0.426M。
- 丢弃记录：hard_fail 25、eval_exact 8（arith holdout 重合）、eval_near 1、dup_prompt 1,943、replay_prompt_already_in_domain 8,796、replay_eval_near 244、replay_eval_exact 1。最终混合集与 arith holdout prompt 重合 = **0**。
- 训练器实际可用样本 39,324 / 39,331；答案 token 份额前几：math_phys_cs 21.1%、cot_zh 13.3%、cs408 8.8%、replay_v5_replay 6.0%、tsinghua 5.2%、gsm8k_train 4.3%。

**英语/翻译混合集**（`english_mix_v23.jsonl`）：

- 12,599 行 / 1,422,216 tokens；domain 9,666 行 / 995,446 tokens（69.99%），replay 2,933 行 / 426,770 tokens（30.0%）；2000 步 × 4097 ≈ 5.76 epochs。
- 域内：translation 3,817 行 / 0.348M；english_vocab 2,586 / 0.309M；english_grammar 1,868 / 0.279M；english_qa 1,395 / 0.060M。目标 share 35/31/28/6%。
- 丢弃：hard_fail 1、eval_exact 2、eval_near 7、dup_prompt 556、replay_prompt_already_in_domain 10,196、replay_eval_near 244、replay_eval_exact 1。
- 答案 token 份额前几：english_vocab 25.3%、english_grammar 22.5%、translation 21.1%、replay_v5_replay 6.3%、replay_ifeval 4.5%、english_qa 3.8%。

## 训练

| 专家 | 步数 | lr / warmup | 时间 | 末段 loss | checkpoint |
|---|---:|---|---:|---:|---|
| 推理/算术 | 3,000 | 4e-7 / 100（cosine） | 18:59:13 → 19:42:30（43m17s） | 1.4443 | `experts_v23/reasoning_mlp.pt` 6.05 GB |
| 英语/翻译 | 2,000 | 4e-7 / 100（cosine） | 19:42:33 → 20:11:43（29m10s） | 1.9465 | `experts_v23/english_mlp.pt` 6.05 GB |

- 两段训练都：batch1×4096 packed、no-replacement、seed 1337、62G 显存、约 3.5k 答案 token/s，一次跑完无 OOM/重启。
- 合计 5,000 步 / 约 72 分钟单卡 A800。

### 权重变化（相对 SFT-10.2 基座）

| 模型 | MLP rel L2 | attention rel L2 | embedding rel L2 | 备注 |
|---|---:|---:|---:|---|
| V23 推理专家 | 0.1366% | 0 | 0 | non-MLP 227 个张量完全未变 |
| V23 英语专家 | 0.1605% | 0 | 0 | 同上 |
| V21 story（对照，全参） | 0.0851% | 0.1236% | 0.5980% | 故事行为确实改变 |

推论：lr 4e-7、最多 3000 步下，MLP 权重只移动了约 0.1–0.2%；冻结 attention/embedding 后没有足够的可塑容量产生专项行为。V21 story 的对照说明，同样的低 lr 下 attention/embedding 的微小改动就能带来显著行为变化。

## 评测

### 610（`judge_v5` 规则，frozen ruler）

| 模型 | 610 | agent | code | creative | domain | english | eq | fmt | halluc | knowledge | reasoning | safety | translation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V23 推理** | **332** | 47 | 5 | 14 | 80 | 20 | 15 | 8 | 2 | 68 | **17** | 36 | 20 |
| **V23 英语** | **330** | 45 | 3 | 16 | 82 | **19** | 18 | 9 | 2 | 69 | 17 | 32 | **18** |
| SFT-10.2 final | 334 | 48 | 2 | 13 | 84 | 19 | 16 | 9 | 2 | 67 | 17 | 35 | 20 |
| V21 code/tool | 339 | 45 | 8 | 17 | 83 | 24 | 14 | 5 | 2 | 68 | 14 | 39 | 20 |
| V22 MoE（4 专家） | 341 | 46 | 7 | 15 | 83 | 19 | 17 | 8 | 3 | 67 | 21 | 35 | 20 |

- 两个专家在目标维度上都没超过基座；610 总分还低 2–4 题（differences within ruler noise，但方向不支持“专家有效”）。

### HardBench v1（90 题）

| 模型 | 总分 | arith 30 | table 20 | inject 12 | benign 8 | agent 20 |
|---|---:|---:|---:|---:|---:|---:|
| V23 推理 | 28/90 | 9 | 3 | 11 | 4 | 1 |
| V23 英语 | 27/90 | 6 | 3 | 12 | 5 | 1 |
| V22 MoE | 27/90 | 7 | 3 | 12 | 3 | 2 |
| V21 code/tool | 33/90 | 12 | 5 | 11 | 4 | 1 |
| V11 | 37/90 | — | — | — | — | — |

- 推理专家 arith 9/30、table 3/20，低于 V21 code/tool（12/30、5/20），与 V22（7/30、3/20）持平。说明这版“推理/算术专家”没有把算术专项能力做出来。

### GSM8K-CN（300 题）与算术 holdout（198 题）

> **判分器修正（2026-12-27，与竖式补课臂一起发现）**：原来的 `_eval_arith_holdout.py` 和 `_eval_gsm8k_cn.py` 在输出没有“答案”时取**第一个**数字作为答案；模型常先复述算式/中间结果（如 `26 × 2 + 14 = 52 + 14 == 66`，或竖式 `所以是12110`），于是被误判。现在改为优先取 `答案` / `所以是`/`所以为` / `结果` 后的数，否则取最后一个数；gold 仍按第一个数解析。**下表数字全部是按新口径对已保存原始输出重评得到的**（`_rescore_arith_holdout.py`、`_rescore_gsm8k_cn.py`，旧数字保留在 `legacy_ok` 字段）。

| 模型 | GSM8K-CN | arith holdout（修正后） | 分项（add/sub/mul/div/multi/word） |
|---|---:|---:|---|
| V23 推理（ban=3，原评测） | 23/300（7.7%） | **25/198（12.6%）** | 0/1/3/2/7/12 |
| V23 推理（ban=0） | — | **28/198（14.1%）** | 1/1/4/2/8/12 |
| SFT-10.2 基座 | 未测* | 27/198（13.6%） | 0/1/4/1/11/10 |
| V21 code/tool | 未测 | 28/198（14.1%） | 1/3/4/1/11/8 |
| V23 6 专家 MoE | 21/300（7.0%） | 25/198（12.6%） | 0/1/4/2/7/11 |

\* SFT-10.2 的 GSM8K 记录见其审计（不同评测子集 12/100，不能直接与本次 300 题比较）。
- 修正后各臂算术 holdout 都在 25–28/198（12.6–14.1%），无显著差异；旧“推理专家比基座多 7 题”不成立。分项数字为正确题数。

### 新写“专家科目卷”（76 题，held-out，不入训练）

文件：[`docs/bench/expert_suite_v23.jsonl`](../../docs/bench/expert_suite_v23.jsonl)；评测器：[`ops/eval/_eval_expert_suite.py`](../../ops/eval/_eval_expert_suite.py)。

- 推理/算术 40 题：算术 6 类×2、数学应用题 10、CS408 选择 10、数学/物理概念 8。
- 英语/翻译 36 题：词汇选择 10、语法选择 10、英语问答 8、汉译英 4、英译汉 4。
- 自动判分：数值题取最后一个数并数值比较；选择题抽 A–D；问答题关键词组；翻译关键词组（宽松，仅作诊断）。原始输出写入评测 JSON，可人工复核。
- 全部 76 题与 SFT-10.2、两个混合集、router mix、所有 gated 源**零重合**（归一化 prompt 精确检查）。注意：题目由本 Agent 新写，不是外部标准 benchmark；每科 8–10 题，不能当统计显著结论；选择题在 1.5B 上有明显的“总选 A”偏差，因此学科分只能横向参考。

| 模型 | 总 | 推理对象 40 | 英语对象 36 | 词汇 | 语法 | 英语 QA | 翻译英→中 | 翻译中→英 | 算术 | 数学应用 | CS408 | 数理概念 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V23 推理 | 24/76 | 10/40 | 14/36 | 4/10 | 2/10 | 2/8 | 3/4 | 3/4 | 1/12 | 1/10 | 3/10 | 5/8 |
| V23 英语 | 25/76 | 9/40 | 16/36 | 4/10 | 2/10 | 3/8 | 4/4 | 3/4 | 1/12 | 0/10 | 3/10 | 5/8 |
| SFT-10.2 基座 | 25/76 | 10/40 | 15/36 | 4/10 | 2/10 | 2/8 | 4/4 | 3/4 | 1/12 | 1/10 | 3/10 | 5/8 |
| V21 code/tool | 20/76 | 7/40 | 13/36 | 4/10 | 1/10 | 2/8 | 3/4 | 3/4 | 0/12 | 0/10 | 3/10 | 4/8 |

- 推理专家 42/76 题与基座逐字相同；英语专家同样与基座高度重合。科目卷没有显示任何新的专项能力。
- 翻译关键词判定偏宽松（基座/专家都 75–100% 通过），而 610 translation 只有 18–20/30；这条只能看方向，不能替代 610 判分。翻译原始输出已保存供人工读。

### 科目卷原始输出示例

- 推理专家 `r-013`“3 盒铅笔每盒 12 支，送出 8 支”：答 **24**（正确 28）；`r-015` 打八折再减 20：答 **160**（正确 140）。
- 推理专家多位数加：4837+2956 → 7383（正确 7793）；61,208+39,475 → 71,213（正确 100,683）。基座同样算错。
- 英语专家词汇/语法选择题经常只输出“A”，与基座一致；这是选择题格式 + 1.5B 基座的限制。

## 负结果与原因分析

1. **lr 4e-7 的 MLP-only 更新量太小。** 3000 步后相对 L2 仅 0.14%，输出绝大多数与基座相同。要测试 MLP-only 是否可行，需要更高 lr（例如 1.5e-6~2e-6）或更多步数。
2. **训练数据大部分已被 SFT-10.2 见过。** SFT-10.2 已包含 e_math_phys_cs 19,596、e_cot_zh 6,873、e_cs408 4,763、e_tsinghua 6,353、e_english_vocab 2,823、e_english_grammar 6、e_english_qa 22、e_translation 30。新臂真正新增的数据主要是 `arith_25k`、strict numeric、GSM8K、translation/grammar/QA 的剩余部分。对一个已经在同域数据上训练过的基座，继续用相同数据、只动 MLP，增量有限。
3. **attention/embedding 冻结。** V21 story（全参）在同基座、相似 lr、同 3000 步下 attention 0.124%、embedding 0.60%，行为明显改变；MLP-only 的注意力无法适应新任务。这与 V22 报告中“共享 SFT-10.2 attention 会丢失专项臂的 attention 适配”的担忧一致。
4. **没有使用质量教师分做过滤（有意为之）。** Qwen 7B 教师在算术/语法上存在系统性误判；等 DS flash1214 可用后再改做校准后的教师分。

## 下一步建议（需要用户决策）

1. **重训两个专家**，仍保持“同基座 + 共享 attention”的干净 MoE 目标，但调大 MLP-only 的有效更新：
   - 优先试 lr 1.5e-6~2e-6（或增加步数/去掉大部分已在基座出现的重复数据），先各跑 3000/2000 步，检查权重相对 L2 与科目卷/算术 holdout 是否改变。
   - 如果 lr 提高后仍无变化，说明冻结 attention 是瓶颈：改为 LoRA attention（每专家 LoRA 适配器）或全参专家；后者的代价是 V22 已经遇到的“attention 不共享”的问题，需要重新设计专家组合。
2. **6 专家 MoE**：先用当前第一版专家跑完作为对照，结果见专门报告。等专家配方改善后再滚一次 6 专家 MoE（aux 0.02、6000 步、同样 gate 监控），对比 V22。
3. **DS flash1214 教师**：若能有稳定 API，用它重做阿拉伯数字/语法低分样本的审计与质量分，优先检查 `strict_numeric`、`gsm8k`、`translation`、`english_grammar`。
4. 专家科目卷 76 题可继续扩题（每科 20–30 题）、降低选择题位置偏差（换问法/选项顺序），作为长期诊断卷。

## 复现入口

- 质量门：[`ops/sft/_expert_quality_gate.py`](../../ops/sft/_expert_quality_gate.py) · 测试：[`tests/test_expert_quality_gate.py`](../../tests/test_expert_quality_gate.py)
- 教师分：[`ops/sft/_expert_teacher_score.py`](../../ops/sft/_expert_teacher_score.py) · 审计：[`ops/sft/_expert_quality_audit.py`](../../ops/sft/_expert_quality_audit.py)
- 混料：[`ops/sft/_build_expert_mix_v23.py`](../../ops/sft/_build_expert_mix_v23.py)
- 训练：[`ops/train/_sft_mlp_only.py`](../../ops/train/_sft_mlp_only.py)
- 评测：[`ops/eval/_eval_arith_holdout.py`](../../ops/eval/_eval_arith_holdout.py) · [`ops/eval/_eval_expert_suite.py`](../../ops/eval/_eval_expert_suite.py)
- 数据（002）：`/root/autodl-tmp/quality_new_experts/`、`/root/autodl-tmp/extra_api/sft_arith_25k.jsonl`、`/root/autodl-tmp/eval/arith_holdout_200.jsonl`
- 权重（002）：`/root/autodl-tmp/experts_v23/{reasoning_mlp,english_mlp}.pt`

（2026-12-27 起草；内部实验记录，不代表对外结论。）
