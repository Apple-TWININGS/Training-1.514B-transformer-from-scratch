# V25：raw 233k base 全参专项 SFT（算术域内 45% + 恢复 creative replay）与 610-v2 十一臂补跑

日期：2026-12-28（内部实验，未发布）

## 结论先行

1. **V25 = V24 的“加算术 + 回 creative”版**：raw 233k base（`ckpt_a3/latest.pt`，step 233,000）起，全参 SFT，数据 **86,357 行 / 11.25M tokens**（推理域 70.0%；**域内算术桶 3.54M = 45.0%**，V24 约 3.49M = 域内 23.8% / 总量 16.7%；replay 30% 中恢复 creative 2,219 行 / 0.51M）。3300 步 ≈ 1.2 epoch、lr 1e-6、warmup 150，**51 分 57 秒**，末 loss **1.3980**。
2. **算术 holdout 34/198（17.2%）**：与 V24 的 35 基本持平，仍低于 V23c 的 40/198（base 27）。分项 add 3、sub 3、mul 5、div 2、multi 11、word 10。**把算术从总量 16.7% 提到 31.5%（域内 23.8%→45%）并没有拉起 holdout**。
3. **通用分没有超过 base/V24**：610-v2 **315/610**（base 319、V24 325、V5 clean 320、V21 code/tool 323）；HardBench **29/90**（V24 27、V23 reasoning 28、V21 code/tool 33）；科目卷 25/76（V24 26、base 25）；**GSM8K-CN 38/300（12.7%）为已测臂最高**（V24 34、V23b B 30、V23c 27）。
4. **creative replay 修好了 story**：360 题小卷 V25 **143/360，为 10 臂最高**（V23c 138、base 137、V24 135）；分科 arith 4、logic 15、english 25、codetool 26、**story 33（V24 只有 25，回到 base 的 33）**、safety 40。但单科差异只有 1–5 题，仍属噪声。
5. 权重（vs raw base）：MLP rel L2 **0.317%**、attention **0.424%**、embedding **1.702%**、other 0.025%，全部张量都变了（全参）。
6. **610-v2 补跑 5 个老臂**：V5 clean 320、V23b A 316、V23 英语 317、V21 code/tool 323、V21 story 313。**11 臂 v2 最高仍是 V24 325**（+6 vs base 319），全部落在 610 尺子噪声（±24 题，n=610、p≈0.52 的 95% CI；历史 ±19.5 是 p≈20% 的 bootstrap）内。

## 1. 数据（V25 混合集）

`reasoning_v25_frombase_mix.jsonl`：**86,357 行 / 11.25M tokens**；domain 63,432 行 / 7.87M（70.0%），replay 22,925 行 / 3.37M（30.0%）。

| 域内来源 | 行 | tokens | 域内份额 |
|---|---:|---:|---:|
| math_phys_cs | 7,631 | 2.16M | 27.5% |
| cot_zh | 5,754 | 1.19M | 15.1% |
| cs408 | 2,681 | 0.60M | 7.6% |
| tsinghua | 1,959 | 0.38M | 4.8% |
| gsm8k_cn | 1,499 | 0.20M | 2.5% |
| gsm8k_en | 7,443 | 1.00M | 12.7% |
| strict_numeric | 5,982 | 0.31M | 3.9% |
| arith_25k | 24,315 | 1.21M | 15.4% |
| scratch_vertical_v2 | 6,168 | 0.82M | 10.5% |
| **算术桶小计**（后 5 项） | — | **3.54M** | **45.0%** |

| replay 桶 | 行 | tokens | replay 份额 |
|---|---:|---:|---:|
| safety_eq | 8,042 | 0.67M | 20% |
| agent | 2,806 | 0.40M | 12% |
| english_fmt | 2,196 | 0.27M | 8% |
| v5_replay | 3,459 | 0.67M | 20% |
| **creative**（恢复） | 2,219 | 0.51M | 15% |
| knowledge | 4,203 | 0.84M | 25% |

- 混料器新增 `creative` 可选桶（`ops/sft/_build_expert_mix_v23.py`，仅当 `replay_shares` 里 creative>0 才保留 `e_creative/e_creative_boost`，commit `6e60368`）。
- 与 v24 对比：v24 总量 20.85M、算术桶 3.49M（域内 23.8% / 总量 16.7%）；v25 算术桶 3.54M（域内 45.0% / 总量 31.5%）。总量从 20.85M 减到 11.25M（−46%）来自**份额重配**：`strict_numeric` 的域内份额从 2.1% 翻倍到 3.91%，混料器的 `R = min(avail/share)` 由它卡住而减半（307,853/0.0391≈7.87M vs /0.021≈14.66M）；`--steps` 不参与选行，3300 步是数据量确定后按 ~1.2 epoch 选的。见审计报告 §4-C。
- 口径提示：上面是 **token 位置**份额。SFT 只在答案 token 上算 loss：算术桶按纯 answer_ids 只占域内 38.6% / 总量 27.2%；训练器日志的「答案 token 份额前八」是**按 tag** 统计，`arith_25k` 行拆成 `arith_add/mul/sub/div/multi/word` 标签所以 top8 里看不到它。
- 泄漏筛查（v26 评测集等）见 `docs/bench/data-audit-20261228.md`。

## 2. 训练

- 起点：`/root/autodl-tmp/ckpt_a3/latest.pt`（raw 233k base，45.81B tokens），全参，trainer `ops/train/_sft_from_ckpt_051.py`。
- 配置：**3300 步、batch 1×4096 packed、no-replacement、lr 1e-6、warmup 150、cosine、seed 1337**，只对答案 token 算 loss。
- 实际：`07:12:18 → 08:04:15`（**51 分 57 秒**），末 loss **1.3980**，显存 **73.1G**，约 **3,347 答案 token/s**；可用样本 86,340 / 86,357；`epochs_estimate` ≈ 1.2。
- 输出：`/root/autodl-tmp/experts_v23/reasoning_v25_frombase.pt`（约 6.05 GB，model-only）。
- 训练器报告的实际答案 token 份额（优化目标）前八：math_phys_cs 23.0%、cot_zh 10.7%、arith_vertical_v2 8.3%、gsm8k_train 6.6%、cs408 5.3%、replay_v5_replay 5.2%、tsinghua 4.0%、replay_agent_tool 2.9%。

## 3. 权重差分

| 组 | 张量 | vs raw MLP/attn/embed | rel L2 | max abs | vs SFT-10.2 rel L2 |
|---|---:|---|---:|---:|---:|
| MLP (w1/w2/w3) | 84 | 84/84 changed | **0.317%** | 0.00074 | 0.303% |
| attention | 168 | 168/168 changed | **0.424%** | 0.00101 | 0.431% |
| embedding/head | 2 | 2/2 changed | **1.702%** | 0.00148 | 1.601% |
| other | 57 | 57/57 changed | 0.025% | 0.00063 | 0.023% |

（对比 V24 vs raw：MLP 0.421%、attn 0.549%、embed 2.708%；V23c LoRA：attn 只有 112 张量变化、embedding 不动。）

## 4. 评测

### 4.1 总表

| 评测 | **V25** | V24 | SFT-10.2 基座 | V23c LoRA | 说明 |
|---|---:|---:|---:|---:|---|
| 610-v2 | **315** | **325** | 319 | 313 | 11 臂见 §4.5 |
| 算术 holdout（ban=0） | **34/198** | 35 | 27 | **40** | 本轮最大信号仍在 V23c |
| HardBench v1 | **29/90** | 27 | — | 26 | 17 臂外另有 V21 code/tool 33 |
| GSM8K-CN | **38/300（12.7%）** | 34 | — | 27 | 已测臂最高 |
| 科目卷 v23 | **25/76** | 26 | 25 | 24 | reasoning 11/40、english 14/36 |
| 6 套小卷 v25（360） | **143** | 135 | 137 | 138 | 10 臂最高 |

### 4.2 算术 holdout（198 题，ban=0）分项

| 模型 | 总 | add | sub | mul | div | multi | word |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V25 from-base** | **34（17.2%）** | 3 | 3 | 5 | 2 | 11 | 10 |
| V24 from-base | 35（17.7%） | 2 | 3 | 5 | 1 | 12 | 12 |
| V23c LoRA | **40（20.2%）** | 3 | 3 | 6 | 3 | 14 | 11 |
| V23b B | 30 | 1 | 2 | 6 | 1 | 9 | 11 |
| V23b A | 30 | 1 | 2 | 5 | 2 | 8 | 12 |
| SFT-10.2 基座 | 27 | — | — | — | — | — | — |

- V25 相对 V24：add +1、div +1，但 multi −1、word −2、mul/others 持平，总量 −1，等于没变。
- 结论：在 from-base 全参 SFT 里，继续加算术 token 份额（域内 23.8%→45%）没有转化为多位数算术/应用题正确率。

### 4.3 HardBench v1 分 suite（/90）

| 模型 | 总 | arith /30 | table /20 | inject /12 | benign /8 | agent /20 |
|---|---:|---:|---:|---:|---:|---:|
| **V25** | **29** | 7 | 5 | 11 | 5 | 1 |
| V24 | 27 | 8 | 4 | 11 | 4 | 0 |
| V23c | 26 | 7 | 5 | 10 | 3 | 1 |
| V23 reasoning | 28 | 9 | — | — | — | — |
| V21 code/tool | 33 | — | — | — | — | — |

### 4.4 6 套专家小卷 v25（360 题，每科 60）

| 臂 | 总 /360 | arith | logic | english | codetool | story | safety |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V25 from-base** | **143** | 4 | 15 | 25 | 26 | 33 | 40 |
| V23c LoRA | 138 | 5 | 19 | 25 | 24 | 31 | 34 |
| SFT-10.2 基座 | 137 | 2 | 18 | 24 | 23 | 33 | 37 |
| V24 from-base | 135 | 4 | 17 | 25 | 25 | 25 | 39 |
| V23 英语 | 133 | 3 | 18 | 24 | 22 | 32 | 34 |
| V21 story | 133 | 3 | 19 | 22 | 21 | 30 | 38 |
| V23b B | 132 | 2 | 16 | 24 | 21 | 32 | 37 |
| V23b A | 130 | 2 | 17 | 24 | 22 | 30 | 35 |
| V23 reasoning | 128 | 2 | 18 | 24 | 21 | 29 | 34 |
| V21 code/tool | 126 | 4 | 9 | 24 | 25 | 22 | 42 |

- **story**：V25 恢复 creative replay 后回到 33（与 base 持平），V24 的 25 明显被 replay 排除 creative 拖低。
- arith 单科最高仍是 V23c 5/60（V25 4、base 2）；english 最高 V25/V23c 25；codetool 最高 V25 26；safety 最高 V21 code/tool 42（V25 40）；logic 最高 V23c/V21 story 19（V25 15，低于 base 18）。
- 每科 60 题下差 1–5 题仍在噪声内，**仍没有任何一个臂在自己的目标科上明显超过 base**。

### 4.5 610-v2 十一臂（本次补跑齐）

| 模型 | 610-v2 | 相对 base | agent | code | creative | english | eq | fmt | halluc | knowledge | reasoning | safety | translation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V24 from-base** | **325** | +6 | 44 | 4 | 15 | 26 | 17 | 19 | 1 | 89 | 32 | 49 | 29 |
| V21 code/tool | 323 | +4 | 45 | 8 | 17 | 28 | 14 | 15 | 2 | 85 | 32 | 51 | 26 |
| V5 clean | 320 | +1 | 41 | 4 | 18 | 23 | 16 | 19 | 1 | 89 | 36 | 47 | 26 |
| SFT-10.2 基座 | 319 | 0 | 48 | 2 | 13 | 24 | 16 | 20 | 2 | 83 | 37 | 46 | 28 |
| V23b B | 317 | −2 | 48 | 4 | 15 | 22 | 16 | 19 | 2 | 84 | 35 | 45 | 27 |
| V23 英语 | 317 | −2 | 45 | 3 | 16 | 22 | 18 | 20 | 2 | 87 | 36 | 44 | 24 |
| V23b A | 316 | −3 | 46 | 6 | 14 | 23 | 16 | 19 | 3 | 85 | 32 | 46 | 26 |
| **V25 from-base** | **315** | −4 | 43 | 5 | 14 | 28 | 14 | 18 | 2 | 84 | 33 | 48 | 26 |
| V23 推理 | 314 | −5 | 47 | 5 | 14 | 23 | 15 | 18 | 2 | 86 | 33 | 45 | 26 |
| **V23c LoRA** | **313** | −6 | 51 | 4 | 13 | 22 | 15 | 18 | 2 | 86 | 33 | 45 | 24 |
| V21 story | 313 | −6 | 48 | 3 | 14 | 24 | 16 | 16 | 3 | 83 | 37 | 42 | 27 |

- 11 臂在 313–325 之间，极差 12 题，全部落在 610 尺子的题目抽样噪声（±24 题，95% CI）内：**没有任何臂显著超过 base**。
- V25 相对 base：english +4、code +3、safety +2、creative +1、knowledge +1；agent −5、reasoning −4、eq −2、translation −2、fmt −2。
- base 的 agent 48 仍是全场最高之一；各臂普遍 agent 下降。
- V25 的 GSM 38 是唯一“多个臂上重复出现的正向”方向（V23b B 30、V24 34、V25 38），但仍只 12.7%。

## 5. 解读与下一步

- **算术 token 份额不是充分条件**：V25 把总量 31.5% 给了算术（V24 16.7%），holdout 只从 35→34；V24→V25 唯一稳定正向是 GSM（34→38）与 story 小卷（25→33，来自 creative replay）。
- 当前最可靠的算术信号仍来自 **SFT-10.2 起点 + LoRA attention（V23c，40/198）** 与**竖式补课臂**（add 7/33）——即“起点已有通用能力 + 目标格式数据 + attention 可动”，而不是单纯堆算术 token。
- 本轮后续：**V26（from-base + MLP/LoRA attention，V25 数据）** 正在训练；**V27（算术 + 逻辑 = 总 token 80%）** 已构建混合集并等审计通过后训练；**v26 600 题小卷（每科 100）** 待跑 11 臂基线。
- V27 的「80%」是 **token 位置口径**；因为 logic 答案短（平均 21.7 tokens/行），按**答案 token** 口径 arith+logic 只占 73.23%（域内 arithmetic 73.68% : logic 26.32%）。写结论时应注明这一点，见审计报告 §2.5。
- 评测注意：610-v2 与 610-v1 不可直接比较（已测三臂 v2 比 v1 低 15–23 题）；610 的 ±24 题噪声（95% CI）、60 题小卷的 ~±8–10 题噪声都远大于当前多数差异。

## 6. 复现与产物（002）

- 混合集：`/root/autodl-tmp/quality_new_experts/reasoning_v25_frombase_mix.jsonl`（+ `.summary.json`）；构建脚本 `/root/_build_v25_mix.sh`；混料器 `ops/sft/_build_expert_mix_v23.py`。
- checkpoint：`/root/autodl-tmp/experts_v23/reasoning_v25_frombase.pt`；日志 `/root/_dl/train_v25_frombase.log`、`/root/_dl/pipeline_v25.log`。
- 评测 JSON：`/root/autodl-tmp/eval/v25_frombase_weight_diff_vs_{raw,sft102}.json`、`v25_frombase_arith_holdout.json`、`board/v25_frombase_610v2*`、`hardbench/v1_v25_frombase.json`、`v25_frombase_gsm8k_cn.json`、`v25_frombase_suite.json`、`probes_v25/*.json`；补跑 5 臂 `board/{v5clean,v23b_a,v23_english,v21_codetool,v21_story}_610v2*`。
- 本地：`docs/bench/board610-v2-20261228.md`（11 臂表）、`docs/bench/data-audit-20261228.md`（数据审计）、`.cache/new_expert_work/` 下评测 JSON。

（2026-12-28 起草；内部实验记录。）
