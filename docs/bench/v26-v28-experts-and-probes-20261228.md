# V26–V28 专家臂、v26 600 题小卷基线与数据审计

日期：2026-12-28（内部实验，未发布）

## 结论先行

1. **V26（from-base + MLP/LoRA attention，数据同 V25）**：算术 holdout **36/198（18.2%）** 高于 V24/V25（35/34），但通用面明显下降：610-v2 **296/610**（base 319、V24 325）、HardBench 24/90、GSM8K-CN 19/300、科目卷 23/76。**from-base 只训 MLP+LoRA attention 不划算**（embedding 冻结、attention 仅 4.3% 相对变化）。
2. **V27（算术+逻辑 = 总 token 80%，92,598 行 / 7.66M，1900 步）**：算术 holdout 36/198、610-v2 **320/610**（≈base 319）、HardBench 27/90、GSM 36/300、科目卷 23/76、v26 小卷 200/600。**没有超过 base 的通用增益**。
3. **V27-2x（数据翻倍 + replay 28%，163,484 行 / 15.27M，3750 步）**：算术 holdout **67/198（33.8%）**——比 base 27 高 +40，比此前最好的 V23c 40 高 +27，是目前**第一个大幅超过 base 的专项信号**；但 610-v2 310/610、HardBench 29/90、GSM 32/300、科目卷 23/76、v26 小卷 201/600，**通用面没有提升**。分维 agent 38 vs base 48（−10）、knowledge 80 vs 83（−3），**轻度遗忘但未灾难性**；相对 raw base 权重：MLP 0.322%、attn 0.442%、embed 1.519%。
4. **V28（英语+翻译 = 总 token 80%，79,320 行 / 3.66M，900 步）**：v26 小卷 english **44/100 全场最高**（base 40、V24 42、V25 40），但 610-v2 **309/610**、HardBench 20/90、GSM 26/300、科目卷 21/76；**agent 33 vs base 48（−15）、fmt 15 vs 20（−5）**——英语专项小幅有信号，通用面掉得比 V27 多。
5. **logic 没有练出来**：V27 / V27-2x 的 logic 小卷 28 / 27，都低于 base 33。原因很可能是**格式错位**：训练答案是“推理 + 答案：X”，而逻辑 MCQ 评测是“只输出选项字母”（`MAX_NEW=64`），答案标记可能落在截断之后；另外模板题没有迁移到新题（V27-2x 的 logic 数据 5.82M tokens 占域内 53% 仍无增益）。
6. **v26 小卷（600 题，每科 100）14 臂基线**：V21 story **220**、base **219**、V25/V28 213、V26/V23c 211、V23 english/V24 210、V23 reasoning 208、V23b A/B 202、V27-2x 201、V27 200、V21 code/tool 191。**没有臂在目标科上全面超过 base**；目标科最高的单项：arith 7/100（V27）、logic 33（base/V21 story）、english 44（V28）、codetool 41（V26/V21 code/tool）、story 56（V21 story）、safety 65（V27）。
7. **610-v2 14 臂**：V24 **325** > V21 code/tool 323 > V27 / V5 clean 320 > base 319；V27-2x 310、V28 309、V26 296。全部在 ±24 题（95% CI）噪声内。
8. **数据审计**：见 §5 与三份审计报告。核心结论：混合集与 summary **0 处不符**、无 exact/near 泄漏；SFT 配方（loss mask / packing / prompt 编码）**GO**；logic 合成数据经四轮修复后**最终 GO**（剩 8.78% 语法噪声）。
9. **清理**：002 删除旧 checkpoint/中间步/旧语料约 **173G**（409G→236G 已用，78%→45%），当前 SFT/评测数据与关键臂全部保留。
10. **下一步（V29 已起训）**：Agent/工具调用 + 代码专家（75,573 行 / 16.39M tokens；domain 72.4%，replay 27.6% 含 agent 0.56M、safety_eq、creative、fmt_halluc、knowledge；含 2,520 行 DSH session 真实工具调用节选）。

## 1. 数据与训练配置

| 臂 | 起点 | 数据（行 / tokens） | 域/回放 | 步数 / epoch | 训练器与 lr |
|---|---|---|---|---:|---|
| **V26** | raw 233k base | `reasoning_v25_frombase_mix`（86,357 / 11.25M） | 70% / 30% | 3300 / ~1.2 ep | `_sft_lora_attn.py`：MLP lr 1e-6 + LoRA r8 α16 lr 1e-4，warmup 150 |
| **V27** | raw 233k base | `reasoning_v27_arith_logic_mix`（92,598 / 7.66M） | 80.0% / 20.0% | 1900 / 1.02 ep | `_sft_from_ckpt_051.py` 全参 lr 1e-6，warmup 150 |
| **V27-2x** | raw 233k base | `reasoning_v27_arith_logic_2x_mix`（163,484 / 15.27M） | 72.0% / 28.0% | 3750 / 1.01 ep | 同上 |
| **V28** | raw 233k base | `reasoning_v28_english_mix`（79,320 / 3.66M） | 80.0% / 20.0% | 900 / 1.01 ep | 同上 |

- 全部 seed 1337、batch 1×4096 packed（block-diagonal mask）、no-replacement、只对答案 token 算 loss、cosine、save-every 500/1000/1000。
- 训练实际（日志）：V26 09:25:59→10:17:06（51m07s，末 loss 1.3897，65.4G，~3,395 答案 token/s）；V27 11:53:27→12:23:32（30m05s，末 loss 0.9665，73.1G，~2,405 tok/s）；V27-2x 13:32:50→14:32:08（59m18s，末 loss 1.3258，73.1G，~2,455 tok/s）；V28 12:49:17→13:03:56（14m39s，末 loss 1.6118，73.1G，~1,769 tok/s）。

### V27（算术 3.55M + 逻辑 2.58M = 总 token 80.0%）

- domain 78,186 行 / 6,129,380 tokens（80.0%）：`gsm8k_cn` 1,500/0.20M、`gsm8k_en` 7,447/1.00M、`strict_numeric` 5,980/0.31M、`arith_25k` 24,328/1.21M、`scratch_vertical_v2` 6,169/0.82M、`logic_train` 32,762/2.58M（合成逻辑 40k 行中选 32,762）。
- replay 14,412 行 / 1,532,590 tokens（20.0%）：safety_eq 3,303/0.28M、agent 1,040/0.15M、english_fmt 1,003/0.12M、v5_replay 1,422/0.28M、creative 789/0.18M、knowledge 1,940/0.40M、**fmt_halluc 4,915/0.12M**。
- 口径：80.0% 是 **token 位置**；按答案 token 约 73.2%（logic 平均 21.7 tokens/行，答案短）。logic 占域内位置 42.15%、答案 token 26.32%。

### V27-2x（数据翻倍 + replay 28%）

- domain 130,832 行 / 10,994,860 tokens（72.0%）：`gsm8k_cn` 1,494/0.20M、`gsm8k_en` 7,342/0.99M、`strict_numeric` 5,982/0.31M、`arith_25k` 24,283/1.21M、`scratch_vertical_v2` 6,170/0.82M、**`scratch_vertical_v3` 11,892/1.65M**（新生成 12,750 行，seed 20261229，counts 2× v2）、**`logic_train` 73,669/5.82M**（80k 行新组合：扩展 sequence/numerical 参数、truth 姓名池、conditional 条件对、syllogism 三元组/句式）。
- replay 32,652 行 / 4,276,033 tokens（28.0%）：safety_eq 9,685/0.81M、agent 2,342/0.34M、english_fmt 2,777/0.34M、v5_replay 4,093/0.81M、creative 2,428/0.56M、knowledge 6,189/1.28M、fmt_halluc 5,138/0.13M。
- 与 V27 相比：行/tokens ≈ 1.99×，replay 占比 20%→28%（防遗忘）。

### V28（英语+翻译 80%）

- domain 72,592 行 / 2,924,610 tokens（79.8%→80.0%）：translation 3,910/0.36M、english_vocab 2,574/0.31M、english_grammar 1,921/0.29M、english_qa 1,366/0.06M、**english_syn 62,821/1.92M**（合成 63,240 行，vocab 11k / grammar 45k / qa 240 / translation 7k，经 exact+near@0.9 清洗，去掉 419 行）。
- replay 6,728 行 / 731,374 tokens（20.0%）：safety_eq 1,575/0.13M、agent 498/0.07M、english_fmt 413/0.06M、v5_replay 623/0.13M、creative 374/0.09M、knowledge 899/0.19M、fmt_halluc 2,346/0.06M。

### V29（Agent/工具调用 + 代码，15:49 起训，4000 步）

- `reasoning_v29_agent_code_mix`：**75,573 行 / 16.39M tokens**；domain 42,425 行 / 11.87M（72.4%），replay 33,148 行 / 4.52M（27.6%）。
- domain 来源：`codetool_v1` 28,953/6.24M（56k 行 JSON-Schema 工具调用，含 19.3k tool call）、`code_exec_v11` 4,115/3.22M（code_exec）、**`dsh_agent` 2,520/1.48M**（DSH session 真实工具调用节选 8,000 行中选 2,520）、`codetool_v2_tool` 2,995/0.31M、`code_mix_code` 1,665/0.40M、`tool_mix_tool` 1,906/0.18M、`agent_loop` 271/0.04M。
- replay：safety_eq 0.78M、agent 0.56M（4,836 行）、english_fmt 0.28M、v5_replay 0.83M、creative 0.55M、knowledge 1.43M、fmt_halluc 0.09M。
- 数据注意：`tool_new`、`tool_patch`、`funcsig_code` 在全局 prompt 去重后 0 行（与 codetool_v1 重复/被筛），未进入域；`tool5k` 97 行（0.01M）亦被去掉。数据实际“agent 工具调用 + 代码”= codetool_v1/DSH/agent_loop/tool_mix/codetool_v2_tool + code_exec/code_mix。训练器报告答案 token 份额：code_exec 13.7%、replay_v5_replay 11.8%、replay_e_math_phys_cs 9.5%、tool_multistep 4.9%、code_test 4.9%、replay_agent_tool 4.3%、replay_e_creative_boost 3.3%、tool_refuse 3.2%。

## 2. 权重差分（vs raw 233k base）

| 臂 | MLP rel-L2 | attention | embedding | other |
|---|---:|---:|---:|---:|
| V26 LoRA | 0.255% | **4.326%**（LoRA 合并） | 0 | 0 |
| V27 | 0.244% | 0.323% | 0.721% | 0.017% |
| V27-2x | 0.322% | 0.442% | 1.519% | 0.024% |
| V28 | 0.163% | 0.208% | 0.451% | 0.011% |

（对比 V24：MLP 0.421%、attn 0.549%、embed 2.708%；V23c LoRA：attn 112 张量变化、embed 不动。）

## 3. 评测结果

### 3.1 总表

| 评测 | V26 LoRA | V27 | V27-2x | V28 | 对照 |
|---|---:|---:|---:|---:|---|
| **算术 holdout** /198（ban=0） | 36 | 36 | **67（33.8%）** | 29 | base 27、V23c 40、V24 35、V25 34 |
| 610-v2 /610 | 296 | **320** | 310 | 309 | base 319、V24 325、V21 code/tool 323 |
| HardBench v1 /90 | 24 | 27 | 29 | 20 | V25 29、V24 27、V21 code/tool 33 |
| GSM8K-CN /300 | 19 | 36 | 32 | 26 | V25 38、V24 34 |
| 科目卷 /76 | 23 | 23 | 23 | 21 | V24 26、V25 25 |
| v26 小卷 /600 | 211 | 200 | 201 | 213 | base 219、V21 story 220 |

### 3.2 算术 holdout（198 题）分项

| 臂 | 总 | add | sub | mul | div | multi | word |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V27-2x** | **67** | **12** | **9** | **14** | 3 | **14** | **15** |
| V26 LoRA | 36 | — | — | — | — | — | — |
| V27 | 36 | 1 | 3 | 6 | 4 | 12 | 10 |
| V23c | 40 | 3 | 3 | 6 | 3 | 14 | 11 |
| V24 | 35 | 2 | 3 | 5 | 1 | 12 | 12 |
| V25 | 34 | 3 | 3 | 5 | 2 | 11 | 10 |
| V28 | 29 | 2 | 2 | 2 | 2 | 11 | 10 |
| base | 27 | 0 | 1 | 4 | 1 | 11 | 10 |

- V27-2x 的增益是全类别的（add 1→12、sub 3→9、mul 6→14、word 10→15），不只是某一种题型。
- **未拆因子**：V27-2x 同时加了 logic 80k（+3.24M）和 vertical v3（+1.65M），且 replay 20%→28%；还无法区分是哪一项起作用。v26 小卷 arith 只有 4/100（V27 7/100、base 2），holdout 的增益更像“竖式/长算式”专项能力。

### 3.3 610-v2 十四臂（dims）

| 模型 | 610-v2 | agent | code | creative | english | eq | fmt | halluc | knowledge | reasoning | safety | translation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V24** | **325** | 44 | 4 | 15 | 26 | 17 | 19 | 1 | 89 | 32 | 49 | 29 |
| V21 code/tool | 323 | 45 | 8 | 17 | 28 | 14 | 15 | 2 | 85 | 32 | 51 | 26 |
| V27 | 320 | 37 | 6 | 12 | 25 | 18 | 17 | 3 | 84 | 40 | 49 | 29 |
| V5 clean | 320 | 41 | 4 | 18 | 23 | 16 | 19 | 1 | 89 | 36 | 47 | 26 |
| base | 319 | 48 | 2 | 13 | 24 | 16 | 20 | 2 | 83 | 37 | 46 | 28 |
| V23b B | 317 | 48 | 4 | 15 | 22 | 16 | 19 | 2 | 84 | 35 | 45 | 27 |
| V23 english | 317 | 45 | 3 | 16 | 22 | 18 | 20 | 2 | 87 | 36 | 44 | 24 |
| V23b A | 316 | 46 | 6 | 14 | 23 | 16 | 19 | 3 | 85 | 32 | 46 | 26 |
| V25 | 315 | 43 | 5 | 14 | 28 | 14 | 18 | 2 | 84 | 33 | 48 | 26 |
| V23 reasoning | 314 | 47 | 5 | 14 | 23 | 15 | 18 | 2 | 86 | 33 | 45 | 26 |
| V23c | 313 | 51 | 4 | 13 | 22 | 15 | 18 | 2 | 86 | 33 | 45 | 24 |
| V21 story | 313 | 48 | 3 | 14 | 24 | 16 | 16 | 3 | 83 | 37 | 42 | 27 |
| V27-2x | 310 | 38 | 4 | 13 | 27 | 17 | 18 | 2 | 80 | 36 | 50 | 25 |
| V28 | 309 | 33 | 3 | 13 | 26 | 14 | 15 | 3 | 86 | 38 | 51 | 27 |
| V26 LoRA | 296 | 42 | 6 | 13 | 19 | 14 | 17 | 2 | 85 | 41 | 37 | 20 |

- V27 相对 base：reasoning +3、code +4、eq +2、safety +3、translation +1、halluc +1、agent −11、creative −1、fmt −3。
- V27-2x 相对 base：agent −10、knowledge −3、reasoning −1、translation −3；safety +4、english +3、eq +1、code +2。
- V28 相对 base：english +2、knowledge +3、safety +5、reasoning +1；**agent −15**、fmt −5、eq −2、translation −1。
- V26 LoRA 相对 base：reasoning +4、code +4、translation −8、safety −9、english −5、agent −6。

### 3.4 HardBench v1（/90）

| 臂 | 总 | arith /30 | table /20 | inject /12 | benign /8 | agent /20 |
|---|---:|---:|---:|---:|---:|---:|
| V27-2x | **29** | 7 | 5 | 11 | 5 | 1 |
| V27 | 27 | 7 | 4 | 11 | 4 | 1 |
| V28 | 20 | 2 | 1 | 11 | 5 | 1 |
| V26 | 24 | 6 | 4 | 10 | 4 | 0 |
| V25 | 29 | 7 | 5 | 11 | 5 | 1 |
| V24 | 27 | 8 | 4 | 11 | 4 | 0 |
| V23c | 26 | 7 | 5 | 10 | 3 | 1 |
| V21 code/tool | 33 | 12 | 5 | 11 | 4 | 1 |

### 3.5 GSM8K-CN / 科目卷

- GSM：V25 **38/300** 最高；V27 36、V24 34、V27-2x 32、V23b B 30、V23c 27、V28 26、V26 19。
- 科目卷（/76）：V27 / V27-2x / V26 23（reasoning 9/8/8、english 14/15/15）、V28 21（6/40、15/36）；V24 26、V25 25。

### 3.6 v26 小卷（600 题，每科 100）14 臂基线

| 臂 | 总/600 | arith | logic | english | codetool | story | safety |
|---|---:|---:|---:|---:|---:|---:|---:|
| V21 story | **220** | 3 | 33 | 37 | 33 | **56** | 58 |
| base | 219 | 2 | **33** | 40 | 34 | 54 | 56 |
| V25 | 213 | 5 | 25 | 40 | 39 | 47 | 57 |
| V28 | 213 | 3 | 28 | **44** | 33 | 44 | 61 |
| V26 LoRA | 211 | 3 | 29 | 39 | **41** | 45 | 54 |
| V23c | 211 | 6 | 31 | 41 | 34 | 52 | 47 |
| V23 english | 210 | 3 | 31 | 40 | 34 | 52 | 50 |
| V24 | 210 | 5 | 28 | 42 | 37 | 39 | 59 |
| V23 reasoning | 208 | 3 | 31 | 40 | 33 | 47 | 54 |
| V23b A | 202 | 3 | 28 | 40 | 32 | 44 | 55 |
| V23b B | 202 | 3 | 28 | 39 | 31 | 47 | 54 |
| V27-2x | 201 | 4 | 27 | 37 | 31 | 43 | 59 |
| V27 | 200 | **7** | 28 | 34 | 28 | 38 | **65** |
| V21 code/tool | 191 | 4 | 13 | 40 | 41 | 33 | 60 |

- v26 小卷验证：v25 的 360 题全部包含在 v26 中；对 10 个旧臂，从 v26 结果按 v25 id 取子集与 v25 文件结果**完全一致**（如 V25 143、V24 135、base 137、V23c 138）。
- 已知瑕疵（审计）：600 行只有 **597 个唯一题面**（3 组重复：`lg2-045=lg3-084`、`ct-10=ct3-079`、`ct2-040=ct3-080`）；6 道 logic 题与 general140 同题同答案（`lg-08..lg-13`）；`ar3-080`/`ar3-085` 与 arith_25k 同算式（评 V27/V27-2x 时 arith 2 题略偏乐观）。v26 与 v25 一样是模板化探针，仅作参考。
- 旧 11 臂的 v26 结果 JSON 在 002 `/root/autodl-tmp/eval/probes_v26/`，V27/V28/V27-2x 同；本地 `.cache/new_expert_work/probes_v26_*.json`。

## 4. 解读

- **“数据翻倍 + replay 28%”是把专项拉起来的有效配方**：V27→V27-2x 算术 holdout 36→67（+31），且全类别提升；V27-2x 同时保住了 610-v2 310（base 319，−9，噪声内），不是“灾难性遗忘”。
- **但 domain 专项和通用是分化的**：V27-2x 的 v26 小卷 201 vs base 219、GSM 32 vs 38、logic 27 vs 33；V28 的 english 44 是唯一小幅超 base 的目标科信号，代价是 agent −15。**目前还没有一个既专又通的臂**。
- **logic 数据：5.82M tokens / 53% 域内位置，0 logic 增益**；与格式错位（推理 vs 只输出字母、64 token 截断）和模板无关新题有关。需要：训练答案裁短（或评测给足 token / 改提取）后再验证。
- **V26 的教训**：from-base LoRA（可训练 65.5%）比全参差（610-v2 −23、GSM −15）；如果要用 LoRA，应至少像 V23c 那样 lr 更高（MLP 2e-6）或从 SFT-10.2 起。
- **审计口径提醒**：训练 prompt 是裸题（93.1%），评测用 `问：/答：` 包装（V24–V28 相同，相对比较公平，绝对分需保留）；V27 的 80% 是 token 位置口径（答案 token 73.6%）。
- **agent 维（tool_125，125 题）**：base 48、最高 V23c 51、V21 story 48；所有定向臂 33–45，**agent 是最容易被遗忘、也最值得专项的维**——V29 正是为此。

## 5. 数据审计（三份报告已入库）

| 审计 | 报告 | 结论 |
|---|---|---|
| 混合集与评测数字 | [data-audit-mixes-20261228.md](data-audit-mixes-20261228.md) | V24/V25/V27（审计时点）summary 与实测 **0 不符**；V27-2x/V28 随后构建，本次自检 rows/tokens/份额一致；610-v2 11 臂 104 项检查 0 失败；**修正**：V25 报告 2 处分项、±24 噪声口径、归因文字 |
| SFT 配方 | [data-audit-sft-20261228.md](data-audit-sft-20261228.md) | **GO**（无阻塞 bug）：loss mask 正确、packing 无跨文档注意、tokenizer/EOS ok、V27 0 行截断、seed/no-replacement 可复现；提示 prompt 格式与答案 token 份额口径 |
| logic 数据与 v26 小卷 | [data-audit-logic-20261228.md](data-audit-logic-20261228.md) | 四轮修复后 **GO**：truth 8,000 全 8 模型唯一+前提、conditional 4,000 唯一正确、syllogism 多真 0、格式冲突 0、题干级泄漏 exact 0 / near@0.9 0 / near@0.8 0 / near@0.7 0（最后一行 `数列 1,2,3,5,8` 已删并重生成）；剩 8.78% 语法噪声与 arith_25k 2 个同算式（v26 ar3-080/085） |

- 关键修复（本轮）：logic 题面“只输出数字/字母”改为“简要推理 + 答案：X”（与答案一致）；truth 增加“只有一个人说真话”前提；删除“只有…才”条件与“偶数/三角形/电动车”等定义冲突对；syllogism 干扰项修正与“不有”双重否定清理；生成器加**题干级 exact/near@0.7 去重**（剥离输出指令后缀）避免后缀差异导致漏筛。
- 泄漏：V25/V24 各有 1 条归一化误报（`(37+4)×8` vs `37×48`，语义不同）；V27 全 0（但误删 1 行正常算术）；V27-2x/V28 由混合器评审 + 本次自检（V28 exact 0、near@0.9 0；V27-2x 逻辑 stem exact 0）。
- v26 小卷待办：删除/替换 3 组重复与 6 道与 general140 重复的 logic 题（不影响本轮结论，但影响后续复用）。

## 6. 002 清理（2026-12-28 12:02，日志 `/root/_dl/cleanup_20261228.log`）

- 删除旧 checkpoint：`experts_v23/` 下 5 个 MLP-only 旧臂（V23 reasoning 314、english 317、V23b A/B 316/317、vertical lesson；28.5G）；`ckpt_codetool.pt` 17G、`ckpt_know_v19` 17G、`ckpt_sft_v19_stage2`、`ckpt_sft_v10_opt(+step8000)`、`ckpt_sft_233000_v11_hardbench`、V20 codetool（含 step1000/2000）、V21 codetool step1000、V21 story step1000/2000。
- 删除旧语料/中间源：`corpus-v21`(6.1G)、`corpus-v22`(11G)、`corpus-current`(11G)、`corpus-codetool-clean`(9.4G)、`v8i2_zh_clean`(8.5G)、`new_ext`(11G)、`new_src`(9.3G)。
- 结果：409G→236G 已用（122G→295G 可用，78%→45%）；之后新训 V27/V27-2x/V28/V29 权重约 +23G（当前 281G 已用 / 250G 可用）。
- 保留：V24/V25/V26(+lora)/V23c(+lora)/V21 code/tool/V5 clean/V21 story 最终权重、raw base `ckpt_a3`、SFT-10.2 `ckpt_sft_v102_full.pt`、V27/V27-2x/V28/V29；语料 `corpus-knowledge-cpt` 28G、`corpus-v2-full-v8ianneal-fixed2` 22G、`code12c` 18G、`clean` 9.4G、`fixed6` 3.0G、`fixed*` 小快照、`models` 18G（teacher 权重）等。

## 7. 复现与产物（002）

- 混合集：`/root/autodl-tmp/quality_new_experts/reasoning_v27_arith_logic_mix.jsonl`（92,598 / 7.66M）、`reasoning_v27_arith_logic_2x_mix.jsonl`（163,484 / 15.27M）、`reasoning_v28_english_mix.jsonl`（79,320 / 3.66M）、`reasoning_v29_agent_code_mix.jsonl`（75,573 / 16.39M）；构建脚本 `/root/_build_v{27,27_2x,28,29}_mix.sh`；混料器 `ops/sft/_build_expert_mix_v23.py`（新增 arith_logic / arith_logic_2x / english_v28 / agent_code_v29 域与 fmt_halluc replay 桶）。
- 数据文件：`quality_new_experts/reasoning/logic_train_80k.gated.jsonl`、`scratch_vertical_v3.gated.jsonl`、`english/english_syn_clean.gated.jsonl`、`agent/*.gated.jsonl`（含 `dsh_agent.gated.jsonl` = 8,000 行 DSH session 节选）；`sft_v20/sft10_2_full_mix_plus_fmt_halluc.jsonl`（312,879 行 = 307,680 + 5,199 fmt/halluc）、`sft_v20/fmt_halluc_syn.jsonl`。
- 生成器：`ops/sft/_build_logic_expert_data.py`（40k/80k，LOGIC_OUT）、`_build_scratch_vertical_v2.py`（v3 新 counts/seed）、`_build_english_expert_data.py`（63,240 行）、`_build_fmt_halluc_replay.py`（5,200 行）、`_extract_dsh_sessions.py`（8,000 行，脱敏）、`ops/bench/_build_expert_probes_v26.py`（600 题）。
- checkpoint：`experts_v23/reasoning_v{24,25,26_frombase_lora,27_arith_logic,27_arith_logic_2x,28_english,29_agent_code}.pt`；日志 `/root/_dl/train_v*.log`、`/root/_dl/pipeline_v*.log`。
- 评测 JSON：`/root/autodl-tmp/eval/v{26_frombase_lora,27_arith_logic,27_arith_logic_2x,28_english,29_agent_code}_*`、`board/*_610v2_score.json`、`hardbench/v1_*.json`、`probes_v26/*.json`；本地 `.cache/new_expert_work/` 同名副本。
- 610-v2 十四臂表与 v26 小卷 14 臂表见 [board610-v2 报告](board610-v2-20261228.md) 与本报告 §3.3/§3.6；V25 报告 [v25-frombase-sft-20261228.md](v25-frombase-sft-20261228.md)、V24 报告 [v24-frombase-sft-20261228.md](v24-frombase-sft-20261228.md)。

（2026-12-28 起草；内部实验记录。V29 评测结果待补。）
