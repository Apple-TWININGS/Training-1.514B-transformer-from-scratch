# V24 / V25 / V27 混合集与评测数字一致性审计（task-6）

**日期**：2026-12-28　**审计**：audit-mixes（数据审计子智能体）
**范围**：002 上 `reasoning_v24_frombase_mix.jsonl`、`reasoning_v25_frombase_mix.jsonl`、`reasoning_v27_arith_logic_mix.jsonl`（只读）；本地 `.cache/new_expert_work/` 与 002 `/root/autodl-tmp/eval/` 评测 JSON；`docs/bench/v24-frombase-sft-20261228.md`、`docs/bench/board610-v2-20261228.md`，并附带核对审计中发现的 `docs/bench/v25-frombase-sft-20261228.md`。
**环境约束执行情况**：审计时 002 GPU 100% 占用（64,291 MiB，V26 训练中）。未运行任何 GPU 作业，未改 002 上的数据、训练脚本、checkpoint；仅在 `/root/_audit/` 放置只读审计脚本与结果 JSON。

---

## 0. 结论速览

| # | 检查项 | 结论 | 关键数字 |
|---|---|---|---|
| 1 | V25 混合集 rows / tokens / 域内与 replay 分布 vs summary | **一致** | 86,357 行 / 11,248,655 tokens；逐源逐组 **0 处不符** |
| 2 | V27 混合集 rows / tokens / 域内与 replay 分布 vs summary | **一致** | 93,844 行 / 7,661,970 tokens；**0 处不符** |
| 3 | V24 对照混合集 vs summary | **一致** | 137,239 行 / 20,846,674 tokens；**0 处不符** |
| 4 | V27「arith+logic=80% of total」 | **成立** | 3,545,890 + 2,583,476 = 6,129,366 = **79.997%** of 7,661,970 |
| 5 | V27「logic_train 实际 38,045 行 / 2.58M tokens」 | **成立** | 38,045 行 / 2,583,476 tokens（=2.58M）；域内 42.15% |
| 6 | V27「replay 20% 含 creative」 | **成立** | replay 1,532,604 = **20.003%**；creative 在 `replay:creative`：996 行 / 229,883 tokens（0.230M，占 replay 15.00%、总量 3.00%） |
| 7 | V25「域内算术桶 45%」「replay 30% 含 creative 2,219 行/0.51M」 | **成立** | 算术桶 3,544,768 = **45.02%** 域内 / 31.51% 总量；replay 30.002%；creative 2,219 行 / 506,232 tokens（0.506M） |
| 8 | 三个最终文件重复 prompt | **一致** | 归一化后重复行 **0**（V24/V25/V27 均为 0）；raw 重复 0；domain∩replay 0 |
| 9 | 与 12 个评测集 exact / near 泄漏 | **基本一致（无真实泄漏）** | V27 全 0；V25/V24 各仅有 1 条 **归一化碰撞误报**（见 §2.6），语义不同的题；其余全 0 |
| 10 | 610-v2 十一臂 score 的 n 与 total | **一致** | 全部 n=610、total=Σdims.ok；002 与本地逐维完全一致 |
| 11 | HardBench / arith holdout / suite / probes 加总 | **一致** | 104 项自动检查 **0 失败**：HardBench 各 suite n 合计 90、ok 合计=总分；arith 分项 n 合计 198、ok 合计=总；suite 76；probes 360（每科 60） |
| 12 | 报告草稿引用数字 | **V24 报告一致；V25 报告 2 处分项错误；board610-v2 有过时陈述** | 见 §3.8、§4 |

**总体判断**：三个混合集的 summary 与文件实测**完全一致**，V25/V27 声明的构成全部成立，未发现真实评测泄漏；评测 JSON 内部自洽、002 与本地一致。报告草稿有 **2 个明确的分项抄写错误**（都在 V25 报告，均不影响总分与结论），另有若干过时陈述/口径注记（不影响任何结论）。V27 混合集可按设计用于训练（是否训练由 lead 决定）。

---

## 1. 口径与方法

- 混料器：`/root/repo/ops/sft/_build_expert_mix_v23.py`，SHA-256 `e5104c95…29f3b`，与本地 `ops/sft/_build_expert_mix_v23.py` **完全一致**（本地相对 git HEAD 有 +17 行的 `creative` 可选 replay 桶改动，即 V25 报告提到的 `6e60368` 内容；远端同版本）。
- token 口径（与混料器/训练器同源）：`tokens = min(len(prompt_ids) + len(answer_ids) + 1, seq + 1)`，`seq=4096`；tokenizer `/root/autodl-tmp/tokenizer65k/tokenizer.json`；对 3 个文件的每一行重新编码逐行重算，再按 `group`（`domain:<src>` / `replay:<bucket>`）和 `tag` 汇总。
- 答案 token 份额：按训练器口径（`_sft_from_ckpt_051.py` L214-220）为**按 tag 聚合**的 `(answer_ids + 1)` 份额（1 = EOS）；本报告表格同时给出**纯 answer_ids** 份额并标注口径。summary 本身**不包含**答案 token 份额。
- 泄漏筛查：完整复刻混料器 `EvalScreen`——prompt 归一化（小写、只留 `0-9a-z` 与汉字）、精确匹配、8-gram containment（eval prompt 的 shingle 被包含比例 ≥0.90）；评测 prompt 去掉 `问：`/`答：` 包装。仅审计 prompt 侧（与混料器一致），未做 answer 侧。
- 评测集 prompt 数（002 实测）：probes_v25 360、probes_v26 600、expert_suite_v23 76、arith_holdout_200 198（文件名单行 198）、gsm8k_cn_eval 300、gsm8k_test 1319、bench300_v3（去 agent）285、tool125 125、supp200 200、general140 140、board610_v1 610、board610_core470 470、board610_v2 610。
- probes_v25 是 probes_v26 的**真子集**：v25 360 行/360 唯一 norm 全部出现在 v26；v26 600 行（每科 100）/597 唯一 norm（3 行为 norm 重复）。后续泄漏筛查用 v26 即可覆盖 v25。
- 评测 JSON 自动检查：610 score 的 n/total/分维、arith 的 by_kind n 与 ok、gsm 的 n 与 records、suite 的 by_subject/by_skill、probes 的 by_subject/records、HardBench 的 suite n/pass，共 104 项，**0 失败**（本地 `.cache/new_expert_work/_audit_mixes/eval_integrity.json`）。

---

## 2. 混合集重算结果

### 2.1 总账（0 处 summary 不一致）

| 指标 | V24 | V25 | V27 |
|---|---:|---:|---:|
| 文件行数 / rows | 137,239 | 86,357 | 93,844 |
| 重算 tokens | 20,846,674（20.85M） | 11,248,655（11.25M） | 7,661,970（7.66M） |
| domain rows | 90,375 | 63,432 | 83,469 |
| domain tokens | 14,659,989（14.66M） | 7,873,838（7.87M） | 6,129,366（6.13M） |
| **实际 domain 份额** | **70.32%** | **70.00%** | **80.00%** |
| replay rows | 46,864 | 22,925 | 10,375 |
| replay tokens | 6,186,685（6.19M） | 3,374,817（3.37M） | 1,532,604（1.53M） |
| **实际 replay 份额** | **29.68%** | **30.00%** | **20.00%** |
| 答案 tokens（纯 answer_ids） | 16,337,427 | 8,524,824 | 4,291,471 |
| 答案 tokens（answer+EOS，训练器口径） | 16,474,666 | 8,611,181 | 4,385,315 |
| 答案 token 份额 domain : replay（纯） | 73.11% : 26.89% | 70.39% : 29.61% | 73.23% : 26.77% |
| 唯一 norm prompt | 137,239 | 86,357 | 93,844 |
| 重复 prompt 行（norm / raw） | 0 / 0 | 0 / 0 | 0 / 0 |
| summary 不符项 | **0** | **0** | **0** |
| summary `epochs_estimate` / 复核 | 0.98 / 0.98 | 1.2 / 1.20 | 1.02 / 1.02 |
| step_budget positions | 20,485,000（5000×4097） | 13,520,100（3300×4097） | 7,784,300（1900×4097） |

- 逐项核对字段：`rows_total`、`tokens_total`、`domain_rows/tokens`、`replay_rows/tokens`、`actual_domain_share`、`domain_sources[*].rows/tokens`（9/9/6 个源）、`replay_groups[*].rows/tokens`（5/6/6 个组），全部相等，没有“summary 有、文件里没有/多出来”的组。
- 三份 summary 的 `drops`：V24 `hard_fail 25, eval_near 1, eval_exact 9, dup_prompt 2,084, replay_prompt_already_in_domain 47,066, replay_eval_near 244, replay_eval_exact 1`；V25 `hard_fail 25, eval_near 1, eval_exact 9, dup_prompt 2,084, replay_prompt_already_in_domain 18,626, replay_eval_near 244, replay_eval_exact 1`；V27 `hard_fail 14, eval_exact 10, eval_near 2, dup_prompt 700, replay_prompt_already_in_domain 111, replay_eval_near 244, replay_eval_exact 1`。
- 最终重复为 0 是合理的：混料器在建集时做了归一化 prompt 去重（丢弃 2,084 / 2,084 / 700 行）与 replay 的 domain 去重。

### 2.2 V25（`reasoning_vertical`，domain 70% + replay 30%）

**域内来源**（行 / tokens / 域内 token 份额；目标份额全部命中）：

| 来源 | 行 | tokens | 域内份额 |
|---|---:|---:|---:|
| math_phys_cs | 7,631 | 2,163,690 | 27.48% |
| cot_zh | 5,754 | 1,188,956 | 15.10% |
| cs408 | 2,681 | 598,434 | 7.60% |
| tsinghua | 1,959 | 377,990 | 4.80% |
| gsm8k_cn | 1,499 | 198,474 | 2.52% |
| gsm8k_en | 7,443 | 1,003,115 | 12.74% |
| strict_numeric | 5,982 | 307,853 | 3.91% |
| arith_25k | 24,315 | 1,210,946 | 15.38% |
| scratch_vertical_v2 | 6,168 | 824,380 | 10.47% |
| **合计** | **63,432** | **7,873,838** | **100.00%** |

- **算术桶（arith_25k + scratch_vertical_v2 + strict_numeric + gsm8k_cn + gsm8k_en）**：45,407 行 / **3,544,768 tokens = 3.54M**，占域内 **45.02%**、占总量 **31.51%**。声明「域内算术桶 45%」**成立**。
- 注意：算术桶按 token 位置是域内 45.02%，但按**答案 token（纯）**只占域内 **38.57%**、总量 **27.15%**（+EOS 口径 27.41%）；因为 strict_numeric 每个答案只有 ≈1.3 个 token、gsm 的 prompt 偏长。若以「对答案 token 的优化权重」衡量，45% 会缩水到约 39% 域内。

**replay 桶**：

| replay 桶 | 行 | tokens | replay 份额 |
|---|---:|---:|---:|
| safety_eq | 8,042 | 674,954 | 20.00% |
| agent | 2,806 | 404,999 | 12.00% |
| english_fmt | 2,196 | 269,991 | 8.00% |
| v5_replay | 3,459 | 674,959 | 20.00% |
| **creative** | **2,219** | **506,232** | **15.00%** |
| knowledge | 4,203 | 843,682 | 25.00% |
| **合计** | **22,925** | **3,374,817** | **100.00%** |

- replay = 3,374,817 / 11,248,655 = **30.002%**；creative 2,219 行 / **506,232 tokens（0.506M）**，占 replay 15.00%、总量 4.50%，**在 replay 中**。声明「replay 30% 含 creative 2,219 行/0.51M」**成立**。

**V25 答案 token 份额（按 group 聚合，纯 answer_ids / 训练器 +EOS）**：

| group | 纯答案份额 | +EOS 份额 |
|---|---:|---:|
| domain:math_phys_cs | 23.18% | 23.03% |
| domain:arith_25k | 10.78% | 10.95% |
| domain:cot_zh | 10.72% | 10.68% |
| replay:knowledge | 8.61% | 8.57% |
| domain:scratch_vertical_v2 | 8.28% | 8.27% |
| domain:gsm8k_en | 6.55% | 6.57% |
| replay:creative | 5.40% | 5.37% |
| domain:cs408 | 5.34% | 5.32% |
| replay:v5_replay | 5.23% | 5.22% |
| replay:safety_eq | 4.85% | 4.90% |
| domain:tsinghua | 4.00% | 3.98% |
| replay:agent | 2.92% | 2.92% |

- summary 不含答案 token 份额；上表为本次实算。V25 报告 §2 的「训练器报告…前八」与训练日志 `/root/_dl/train_v25_frombase.log` L9 **逐字一致**（math_phys_cs 23.0%、cot_zh 10.7%、arith_vertical_v2 8.3%、gsm8k_train 6.6%、cs408 5.3%、replay_v5_replay 5.2%、tsinghua 4.0%、replay_agent_tool 2.9%），且与上表 +EOS 列四舍五入一致。**注意**：训练器 top8 是**按 tag** 统计——`arith_25k` 的行带 `arith_add/mul/sub/div/multi/word` 标签被拆散，故 top8 看不到 arith_25k 总量；若按算术桶聚合，其答案份额为 27.41%（+EOS）/ 27.15%（纯）。

### 2.3 V27（`arith_logic`，domain 80% + replay 20%）

**域内来源**（行 / tokens / 域内 token 份额；目标份额全部命中）：

| 来源 | 行 | tokens | 域内份额 | 占总量 |
|---|---:|---:|---:|---:|
| gsm8k_cn | 1,500 | 198,585 | 3.24% | 2.59% |
| gsm8k_en | 7,447 | 1,003,407 | 16.37% | 13.10% |
| strict_numeric | 5,980 | 307,744 | 5.02% | 4.02% |
| arith_25k | 24,328 | 1,211,770 | 19.77% | 15.82% |
| scratch_vertical_v2 | 6,169 | 824,384 | 13.45% | 10.76% |
| **logic_train** | **38,045** | **2,583,476** | **42.15%** | **33.72%** |
| **合计** | **83,469** | **6,129,366** | **100.00%** | **79.997%** |

- **算术（5 源）**：45,424 行 / **3,545,890 tokens = 3.546M**（≈3.55M，声明写 3.54M 是截断；见 §4-C）→ 占总量 46.28%、占域内 57.85%。
- **逻辑（logic_train）**：**38,045 行 / 2,583,476 tokens = 2.583M** → 占总量 33.72%、域内 42.15%。声明「logic_train 实际 38,045 行 / 2.58M tokens」**成立**。
- **arith + logic** = 3,545,890 + 2,583,476 = **6,129,366 = 79.997% of 7,661,970** → 「80.0% of total」**成立**（这是 token 位置口径；domain 的构成只有算术+逻辑，实际 domain 份额 79.997%）。
- 预算约束：domain 6.13M 由 `gsm8k_cn` 可用 198,585 / 目标 3.24% ≈ 6.129M 卡住（`R = min(avail/share)`），rest 按份额放量，恰好填满；`--steps 1900` 只决定 `epochs_estimate`（7,784,300/7,661,970 ≈ 1.02），不参与选行。

**replay 桶**：

| replay 桶 | 行 | tokens | replay 份额 |
|---|---:|---:|---:|
| safety_eq | 3,671 | 306,520 | 20.00% |
| agent | 1,247 | 183,934 | 12.00% |
| english_fmt | 1,003 | 122,645 | 8.00% |
| v5_replay | 1,594 | 306,506 | 20.00% |
| **creative** | **996** | **229,883** | **15.00%** |
| knowledge | 1,864 | 383,116 | 25.00% |
| **合计** | **10,375** | **1,532,604** | **100.00%** |

- replay = 1,532,604 / 7,661,970 = **20.003%**；**creative 在 replay 里**（`replay:creative`，996 行 / 229,883 tokens = 0.230M，占 replay 15.00%、总量 3.00%）。声明「replay 20% 含 creative 0.23M」**成立**。

**V27 答案 token 份额（按 group 聚合）**：

| group | 纯答案份额 | +EOS 份额 |
|---|---:|---:|
| domain:arith_25k | 21.42% | 21.52% |
| domain:logic_train | 19.27% | 19.73% |
| domain:scratch_vertical_v2 | 16.45% | 16.24% |
| domain:gsm8k_en | 13.01% | 12.90% |
| replay:knowledge | 7.72% | 7.60% |
| replay:creative | 4.88% | 4.80% |
| replay:v5_replay | 4.83% | 4.76% |
| replay:safety_eq | 4.38% | 4.37% |
| domain:gsm8k_cn | 2.89% | 2.86% |
| replay:agent |2.61% | 2.59% |
| replay:english_fmt | 2.34% | 2.32% |
| domain:strict_numeric | 0.18% | 0.32% |

- **答案 token 份额 vs token 份额**：arith+logic 占 token 80.00%，但占答案 token 只有 **73.23%**（+EOS 73.57%）；domain : replay 的答案份额是 73.23% : 26.77%，而 token 份额是 80.00% : 20.00%。域内算术 : 逻辑：token 57.85% : 42.15%，**答案 token 73.68% : 26.32%**——logic_train 平均每行 67.9 tokens 但答案只有 21.7 tokens（prompt 偏长），故 42.15% 的 token 份额只对应 19.27% 的总答案份额。这是「80%」声明唯一需要读者注意的口径（不影响声明本身的正确性）。

### 2.4 V24 对照（及 V24 报告 §1/§2/§3 数字核对）

**域内来源**（行 / tokens / 域内份额）：math_phys_cs 22,736 / 6,435,634 / 43.90%；cot_zh 11,979 / 2,477,543 / 16.90%；cs408 4,865 / 1,084,869 / 7.40%；tsinghua 6,098 / 1,172,811 / 8.00%；gsm8k_cn 1,438 / 190,631 / 1.30%；gsm8k_en 7,292 / 982,202 / 6.70%；strict_numeric 5,982 / 307,853 / 2.10%；arith_25k 23,841 / 1,187,457 / 8.10%；scratch_vertical_v2 6,144 / 820,989 / 5.60%；合计 90,375 / 14,659,989 / 100%。
**replay**：safety_eq 18,740 / 1,570,765（25.39%）；agent 6,485 / 942,459（15.23%）；english_fmt 3,290 / 406,305（**6.57%，低于目标 8%**，可用行不足）；v5_replay 7,302 / 1,382,282（22.34%）；knowledge 11,047 / 1,884,874（30.47%）；creative 不在 replay。合计 46,864 / 6,186,685。因 english_fmt 未填满，V24 实际 domain 70.32% / replay 29.68%（报告写 70.3%/29.7%，**一致**）。

V24 报告数字逐项核对：

| 报告表述 | 实测 | 结论 |
|---|---|---|
| 137,239 行 / 20.85M tokens | 137,239 / 20,846,674 | 一致 |
| 推理域 90,375 行 / 14.66M（70.3%）；replay 46,864 行 / 6.19M（29.7%） | 90,375 / 14,659,989（70.32%）；46,864 / 6,186,685（29.68%） | 一致 |
| 9 个域内源的行/tokens（22,736/6.44M、11,979/2.48M、4,865/1.08M、6,098/1.17M、1,438/0.19M、7,292/0.98M、5,982/0.31M、23,841/1.19M、6,144/0.82M） | 逐项相符（见上） | 一致 |
| 5 个 replay 组（18,740/1.57M、6,485/0.94M、3,290/0.41M、7,302/1.38M、11,047/1.88M） | 逐项相符 | 一致 |
| hard_fail 25、eval_near 1、eval_exact 9、dup_prompt 2,084 | summary drops 完全一致 | 一致 |
| 所选行与 610 / GSM eval / arith holdout 零重合 | 实测 prompt 侧 0 重合（仅 probes 碰撞，报告未声称筛 probes） | 一致 |
| 算术桶 ≈3.5M（3.49M）域内 24%、总量约 17% | 3,489,132；域内 23.80%、总量 16.74% | 一致 |
| math_phys_cs 6.44M（44%）、cot_zh 2.48M（17%） | 43.90%、16.90% | 一致 |
| 5000 步 × 4097 = 20.49M 位置 ≈ 0.98 epoch | 20,485,000；0.9827 | 一致 |
| 答案 token 份额前八（按 tag top8） | 用 (answer+1) 口径复算：math 35.8%、cot 11.6%、tsinghua 6.5%、replay_v5_replay 5.5%、cs408 5.0%、arith_vertical_v2 4.3%、replay_agent_tool 3.5%、gsm8k_train 3.4% | 一致（口径为 answer+EOS；纯 answer_ids 下 math_phys_cs=35.98%） |
| 权重差分（见 §3.7） | 全部相符 | 一致 |
| 训练日志：78 分 22 秒、末 loss 1.5428、约 3,460 答案 token/s | 日志 04:33:43→05:52:05、5,000 步末 loss 1.5428、3,462 答案 token/s | 一致 |

### 2.5 算术 / 答案份额的口径对照（重要提示）

| 指标 | V24（算术桶） | V25（算术桶） | V27（arith+logic） |
|---|---:|---:|---:|
| token 占总量 | 16.74% | 31.51% | **80.00%** |
| token 占域内 | 23.80% | 45.02% | 100%（domain 即 arith+logic） |
| 答案 token 占总量（纯） | 13.94% | 27.15% | **73.23%** |
| 答案 token 占域内（纯） | 19.07% | 38.57% | 100%；其中 arith 73.68% / logic 26.32% |

- 结论：「V25 把算术从总量 16.7% 提到 31.5%（域内 23.8%→45%）」「V27 算术+逻辑=总 token 80%」在 **token 位置口径**下都正确。
- 但 SFT 只在答案 token 上算 loss：V27 的 arith+logic 在答案 token 上只占 73.2%（逻辑尤其只有 26.3% 的域内答案份额）；V25 的算术桶在答案 token 上只占总量 27.2%、域内 38.6%。写报告时建议注明这一口径差，避免把「80% token」读成「80% 学习信号」。

### 2.6 重复 prompt 与评测泄漏

**重复**：三个文件最终均 **0 重复**（归一化后唯一 prompt 数 = 行数；raw 重复 0；domain 与 replay 的 norm prompt 交集 0）。建集时去掉的重复见 §2.1 drops。

**泄漏**（按混料器 EvalScreen 口径重新全量检查；exact / near 命中数）：

| 评测集（prompt 数） | V24 exact / near | V25 exact / near | V27 exact / near |
|---|---:|---:|---:|
| probes_v25（360） | 1 / 0 | 1 / 0 | 0 / 0 |
| probes_v26（600） | 1 / 0 | 1 / 0 | 0 / 0 |
| expert_suite_v23（76） | 0 / 0 | 0 / 0 | 0 / 0 |
| arith_holdout_200（198） | 0 / 0 | 0 / 0 | 0 / 0 |
| gsm8k_cn_eval（300） | 0 / 0 | 0 / 0 | 0 / 0 |
| gsm8k_test（1319） | 0 / 0 | 0 / 0 | 0 / 0 |
| board610_v1（610） | 0 / 0 | 0 / 0 | 0 / 0 |
| board610_v2（610） | 0 / 0 | 0 / 0 | 0 / 0 |
| board610_core470（470） | 0 / 0 | 0 / 0 | 0 / 0 |
| bench300_v3（285）、tool125、supp200、general140 | 0 / 0 | 0 / 0 | 0 / 0 |

**唯一命中（V24、V25 各 1 条，属误报而非真实泄漏）**：

- 训练行（`domain:arith_25k`，tag `arith_multi`）：`计算 (37 + 4) × 8，写出过程。` → 答案 **328**（=41×8）。
- 探针（probes_v25 / v26 `ar-11`，arith/mul）：`计算 37 × 48，写出过程。` → 答案 **1776**。
- 两者**语义不同**；只是归一化（去掉 `+ × ( )` 等非字母数字/汉字）后都变成 `计算3748写出过程`，触发 `eval_exact`。V25/V24 的建集筛选列表里没有 probes_v25/v26，因此保留该行；**V27 的筛选列表含 probes_v26**，该行被判 `eval_exact` 丢弃（V27 文件里 0 条），属于混料器归一化过激造成的 1 行误删，不影响 V27 构成。
- 该探针题 V25 答对（probes_v25_v25_frombase ar-11 ok=True），V24 也答对；因题目不同，**不构成泄题**，不影响 143/360 与 135/360 的有效性。
- 其它任何评测集（含 610 v1/v2 全部组件、general140、suite、arith、gsm）均无 exact/near 命中；V27 新建的 probes_v25/v26、suite_v23 覆盖后仍 **全 0**。V27 的 eval 筛选列表未含 general140 与 probes_v25，但两者分别 0 命中/已被 v26 覆盖。

---

## 3. 评测数字一致性

### 3.1 610-v2（11 臂；n=610、total=Σdims.ok；002 与本地逐维一致）

| 模型 | 610-v2 | agent | code | creative | english | eq | fmt | halluc | knowledge | reasoning | safety | translation | Σdims |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V24 from-base** | **325** | 44 | 4 | 15 | 26 | 17 | 19 | 1 | 89 | 32 | 49 | 29 | 325 |
| V21 code/tool | 323 | 45 | 8 | 17 | 28 | 14 | 15 | 2 | 85 | 32 | 51 | 26 | 323 |
| V5 clean | 320 | 41 | 4 | 18 | 23 | 16 | 19 | 1 | 89 | 36 | 47 | 26 | 320 |
| SFT-10.2 基座 | 319 | 48 | 2 | 13 | 24 | 16 | 20 | 2 | 83 | 37 | 46 | 28 | 319 |
| V23b B | 317 | 48 | 4 | 15 | 22 | 16 | 19 | 2 | 84 | 35 | 45 | 27 | 317 |
| V23 英语 | 317 | 45 | 3 | 16 | 22 | 18 | 20 | 2 | 87 | 36 | 44 | 24 | 317 |
| V23b A | 316 | 46 | 6 | 14 | 23 | 16 | 19 | 3 | 85 | 32 | 46 | 26 | 316 |
| **V25 from-base** | **315** | 43 | 5 | 14 | 28 | 14 | 18 | 2 | 84 | 33 | 48 | 26 | 315 |
| V23 推理 | 314 | 47 | 5 | 14 | 23 | 15 | 18 | 2 | 86 | 33 | 45 | 26 | 314 |
| **V23c LoRA** | **313** | 51 | 4 | 13 | 22 | 15 | 18 | 2 | 86 | 33 | 45 | 24 | 313 |
| V21 story | 313 | 48 | 3 | 14 | 24 | 16 | 16 | 3 | 83 | 37 | 42 | 27 | 313 |

- 全部 11 个文件：`n=610`、`total = Σdims.ok`、`Σdims.n=610`；002 `/root/autodl-tmp/eval/board/*_610v2_score.json` 与本地 `.cache/new_expert_work/` 的 total 与逐维 ok **完全一致**。补跑 5 臂：v5clean 320、v23b_a 316、v23_english 317、v21_codetool 323、v21_story 313（v21_story 本地与 002 都已就位）。
- `board610-v2-20261228.md` 的五臂表（V24 325、base 319、V23b B 317、V23 推理 314、V23c 313）及各维数值 **全部与 JSON 相符**；分维差陈述（V24 vs base：knowledge +6、safety +3、english +2、creative +2、code +2、eq +1；agent −4、reasoning −5、halluc −1、fmt −1；V23c vs base：agent +3、knowledge +3、code +2；reasoning −4、translation −4、english −2、fmt −2、eq −1）**正确**（V24 另有 translation +1 未列出，属省略非错误）。
- `v25-frombase-sft-20261228.md` §4.5 的十一臂表与相对差（V25 vs base：english +4、code +3、safety +2、creative +1、knowledge +1；agent −5、reasoning −4、eq −2、translation −2、fmt −2）**全部正确**；313–325、极差 12 题 **正确**。
- **过时陈述**：`board610-v2-20261228.md` §3 仍写「其余老臂（V21 code/tool、V21 story、V5 clean、V23b A、V23 英语、V23 竖式补课等）尚未跑 v2」、§4 只列「四臂」JSON，而 002/本地已有十一臂 v2 结果（本轮补跑 5 臂 + V25）。不影响表内数字，但需同步/注明日期。

### 3.2 HardBench v1（90 = arith 30 + table 20 + inject 12 + benign 8 + agent 20）

| 模型 | 总分 | arith /30 | table /20 | inject /12 | benign /8 | agent /20 | Σn / pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V25** | **29** | 7 | 5 | 11 | 5 | 1 | 90 / 29 |
| V24 | 27 | 8 | 4 | 11 | 4 | 0 | 90 / 27 |
| V23 reasoning | 28 | 9 | 3 | 11 | 4 | 1 | 90 / 28 |
| V23b B | 26 | 7 | 4 | 10 | 3 | 2 | 90 / 26 |
| V23b A | 26 | 7 | 5 | 10 | 3 | 1 | 90 / 26 |
| **V23c** | **26** | **7** | **5** | **10** | **3** | **1** | 90 / 26 |
| V23 英语 | 27 | 6 | 3 | 12 | 5 | 1 | 90 / 27 |
| V23 竖式补课 | 23 | 6 | 3 | 10 | 4 | 0 | 90 / 23 |
| V21 code/tool | 33 | 12 | 5 | 11 | 4 | 1 | 90 / 33 |
| MoE V23 | 28 | 7 | 4 | 12 | 3 | 2 | 90 / 28 |

- 002 `/root/autodl-tmp/eval/hardbench/v1_*.json`（15 个文件）与本地 10 个文件：所有 suite 的 n 合计均为 **90**、pass 合计=总分；**一致**。
- 报告核对：`v24-frombase-sft-20261228.md` §3.3 全部正确（V24 27=8/4/11/4/0；V23c 26=7/5/10/3/1；V23b B 26=7/4/10/3/2；V23 reasoning 28=9/3/11/4/1；V21 code/tool 33=12/5/11/4/1）。
- **错误 #1**：`v25-frombase-sft-20261228.md` §4.3 的 **V23c 行写「26 | 7 | 4 | 11 | 4 | —」**；实测 V23c = **26 | 7 | 5 | 10 | 3 | 1**（v24 报告里的 7/5/10/3/1 才是对的）。总分 26 不受影响。V25 报告其余行（V25 29、V24 27、V23 reasoning arith 9、V21 code/tool 33）均正确。

### 3.3 arith holdout（198；by_kind 加总=198 且 ok 合计=总）

| 模型（口径） | 总/198 | add | sub | mul | div | multi | word |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V25** | **34** | 3 | 3 | 5 | 2 | 11 | 10 |
| V24 | 35 | 2 | 3 | 5 | 1 | 12 | 12 |
| V23c | **40** | 3 | 3 | 6 | 3 | 14 | 11 |
| V23b B（verticalmix） | 30 | 1 | 2 | 6 | 1 | 9 | 11 |
| V23b A（lr2e6） | 30 | 1 | 2 | 5 | 2 | 8 | 12 |
| V23 推理（ban0, rescored） | 28 | 1 | 1 | 4 | 2 | 8 | 12 |
| SFT-10.2 基座（rescored） | 27 | 0 | 1 | 4 | 1 | 11 | 10 |
| V21 code/tool（rescored） | 28 | 1 | 3 | 4 | 1 | 11 | 8 |
| V23 竖式补课（rescored） | 21 | 7 | 0 | 1 | 0 | 4 | 9 |

- 所有 `*_arith_holdout*.json`：n=198、Σby_kind.n=198、Σby_kind.ok=ok、records ok 数=ok；**一致**。
- V25 报告 §4.2 的 V25/V24/V23c/基座数值正确；「V25 相对 V24：add +1、div +1、multi −1、word −2」正确。
- **错误 #2**：`v25-frombase-sft-20261228.md` §4.2 的 **V23b B 行写「30 | 1 | 2 | 5 | 2 | 8 | 12」**——这实际是 **V23b A** 的分布；实测 V23b B（verticalmix）= **30 | 1 | 2 | 6 | 1 | 9 | 11**。总分 30 与 V23b A 行本身（1/2/5/2/8/12）正确。V24 报告里的 V23b B（1/2/6/1/9/11）是对的。

### 3.4 GSM8K-CN（300）

| 模型 | ok/300 | rate |
|---|---:|---:|
| **V25** | **38** | 12.7% |
| V24 | 34 | 11.3% |
| V23b B（verticalmix） | 30 | 10.0% |
| V23c | 27 | 9.0% |
| V23 推理（002 `.rescored.json`） | **23** | 7.7% |
| V23 推理（旧 `.json` / 本地 `.cache` 副本） | 18 | 6.0% |
| V23b A（lr2e6） | 19 | 6.3% |
| V23 竖式补课（002 `.rescored.json`） | 27 | 9.0% |
| MoE V23（rescored） | 21 | 7.0% |

- V24 报告 §3.3 的 **V23 推理 23/300（7.7%）** 与 002 的 `v23_reasoning_gsm8k_cn.json.rescored.json`（ok=23）**一致**；但本地 `.cache/new_expert_work/v23_reasoning_gsm8k_cn.json` 仍是旧口径 18（缺 `.rescored.json`）——**本地缓存缺件，报告没有错**。建议补拉 `v23_reasoning_gsm8k_cn.json.rescored.json`、`v23_reasoning_vertical_lesson_gsm8k_cn.json.rescored.json`、`moe_v23_gsm8k_cn.json.rescored.json`。
- V25 报告「GSM 38/300（12.7%）为已测臂最高（V24 34、V23b B 30、V23c 27）」**正确**（已测臂中 38 最大）。
- V24 报告其余（B 30、V23c 27）正确。

### 3.5 科目卷 v23（76 = reasoning 40 + english 36）

| 模型 | ok/76 | reasoning | english |
|---|---:|---:|---:|
| V24 | 26 | 11/40 | 15/36 |
| V25 | 25 | 11/40 | 14/36 |
| V23b B | 26 | 12/40 | 14/36 |
| V23c | 24 | 9/40 | 15/36 |
| V23 推理 | 24 | 10/40 | 14/36 |
| SFT-10.2 基座 | 25 | 10/40 | 15/36 |
| V21 code/tool | 20 | 7/40 | 13/36 |
| V23 竖式补课 | 25 | 10/40 | 15/36 |

- all suite 文件 n=76、by_subject/by_skill/records 加总均吻合；**一致**。
- V24 报告 §3.3（26/76、11/40、15/36）与 §3.3 分项（math_phys 6/8、arith 0/2×5 + word 1/2、math_reason 1/10）**正确**；V25 报告（25/76、11/40、14/36）**正确**。

### 3.6 probes_v25（360，每科 60）

| 臂 | 总/360 | arith | logic | english | codetool | story | safety |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V25 from-base** | **143** | 4 | 15 | 25 | 26 | 33 | 40 |
| V23c LoRA | 138 | 5 | 19 | 25 | 24 | 31 | 34 |
| SFT-10.2 base | 137 | 2 | 18 | 24 | 23 | 33 | 37 |
| V24 from-base | 135 | 4 | 17 | 25 | 25 | 25 | 39 |
| V23 英语 | 133 | 3 | 18 | 24 | 22 | 32 | 34 |
| V21 story | 133 | 3 | 19 | 22 | 21 | 30 | 38 |
| V23b B | 132 | 2 | 16 | 24 | 21 | 32 | 37 |
| V23b A | 130 | 2 | 17 | 24 | 22 | 30 | 35 |
| V23 推理 | 128 | 2 | 18 | 24 | 21 | 29 | 34 |
| V21 code/tool | 126 | 4 | 9 | 24 | 25 | 22 | 42 |

- 10 个 probes_v25 文件：n=360、Σby_subject.n=360（每科恰 60）、Σby_subject.ok=ok、records ok 数=ok；002 `/root/autodl-tmp/eval/probes_v25/` 与本地**数值完全一致**。
- V25 报告 §4.4 全表、V24 报告 §3.4 全表（9 臂）**逐格正确**；V25 报告「10 臂最高」正确（max 143）；「arith 最高 V23c 5、english 最高 V25/V23c 25、codetool 最高 V25 26、safety 最高 V21 code/tool 42、logic 最高 V23c/V21 story 19」**正确**。
- V24 报告 §3.4 的 v24 旧 144 题基线（base 46、V21 code/tool 50、V21 story 46、V23c 43、V23 reasoning 42、V23 english 42、V23b A/B 41）与本地 probes_v24 文件**逐项一致**。

### 3.7 权重差分与训练日志（报告 §2/§3 相关数字）

| 对比 | MLP rel L2 | attention rel L2 | embedding rel L2 | other | 变化张量 |
|---|---:|---:|---:|---:|---|
| V24 vs raw base | 0.421% | 0.549% | 2.708% | 0.034% | 全部（84+168+2+57=311） |
| V24 vs SFT-10.2 | 0.312% | 0.431% | 1.401% | 0.021% | 全部 |
| V25 vs raw base | 0.317% | 0.424% | 1.702% | 0.025% | 全部 |
| V25 vs SFT-10.2 | 0.303% | 0.431% | 1.601% | 0.023% | 全部 |

- 与 002 上 `v24_frombase_weight_diff_vs_{raw,sft102}.json`、`v25_frombase_weight_diff_vs_{raw,sft102}.json` 的 `rel_l2` 及 `max_abs` 四舍五入完全一致；V24/V25 报告 §3 权重表**正确**（V23c 权重差分数字不在本次核对范围，未复核）。
- 训练日志：V25 `可用样本 86,340 / 86,357`、末 loss 1.3980、3,347 答案 token/s、07:12:18→08:04:15 —— 与 V25 报告一致（日志 L8/L9/L43、首尾时间）；V24 可用样本 137,163/137,239、末 loss 1.5428、3,462 答案 token/s、78 分 22 秒 —— 与 V24 报告一致。

### 3.8 报告数字对照结果汇总

| 报告 | 核对结果 | 不一致处 |
|---|---|---|
| `v24-frombase-sft-20261228.md` | §1 数据、§2 权重/日志、§3.1–§3.4 全部与 JSON/日志/002 一致 | **未发现数字错误**（仅口径注记见 §4） |
| `board610-v2-20261228.md` | 五臂表、各维、差值、构成数（合计 610、general140 构成 140）、base 在 domain 84/140、general140 69/140（由 core 250 + v2 319 反推、与 core 报告自洽）全部一致 | 过时陈述「其余老臂尚未跑 v2 / 四臂」（实际 11 臂）；「±19.5」与「v2 比 v1 低 10–15」口径问题（§4） |
| `v25-frombase-sft-20261228.md` | 数据表、Holdout 总表、610-v2 十一臂表、GSM/suite/probes 表、权重、日志均正确 | **2 处分项错误**（§4-A）；另有口径/引用问题（§4-C） |

---

## 4. 不一致与需修正项（按严重度）

### A. 明确错误（2 处，均在 V25 报告；不影响总分与结论）

1. **V25 报告 §4.2 arith holdout 表，V23b B 分项错误**。写成 `30 | 1 | 2 | 5 | 2 | 8 | 12`；实测 `add 1 / sub 2 / mul 6 / div 1 / multi 9 / word 11`（=30）。写成了 V23b A 的分布。同表 V23b A 行正确；V24 报告中的 V23b B 行正确。
2. **V25 报告 §4.3 HardBench 表，V23c 分桶错误**。写成 `26 | 7 | 4 | 11 | 4 | —`；实测 `26 | arith 7/30 | table 5/20 | inject 10/12 | benign 3/8 | agent 1/20`。V24 报告中的 `(7/5/10/3/1)` 正确。

### B. 过时 / 需同步

3. **`board610-v2-20261228.md` §3 末条与 §4**：仍称「其余老臂…尚未跑 v2」「四臂结果 JSON」。002 与本地实际已有 **11 臂** v2 结果（补跑 5 臂：V5 clean 320、V23b A 316、V23 英语 317、V21 code/tool 323、V21 story 313；加 V25 315）。建议同步该段或注明「后续补跑见 V25 报告 §4.5」。

### C. 口径 / 表述问题（建议修正文字，不改数字结论）

4. **「±19.5 题」的适用性**：该数来自 `docs/bench/judge-reliability-20261124.md` 的行级 bootstrap 95% CI，样本是 v8.15（125/610 ≈ 20.5%）的低分之卷。按标准二项分布，n=610、p≈0.52 时 95% CI 应为 **±24.2 题**（±3.97pp）；±19.5 只对应 p≈0.20 或约 90% CI。当前 V24/V25 报告在 315–325/610 的分数段引用 ±19.5 做题级噪声**偏小约 20%**。结论方向不变（最大差 6 题，远小于 ±24）。建议：要么改用 **±24**，要么明确写「±19.5 来自 p≈20% 的历史 bootstrap，当前分数段约 ±24；或按配对/重测设计另算」。
5. **「v2 往往比 v1 低约 10–15 题」**（board610-v2 §2）：用已有 v1 配对实测为 base 334→319（−15）、V23b B 340→317（−23）、V23 推理 332→314（−18）；「10–15」低估了后两臂，建议改「已测三臂低 15–23 题」。
6. **V25 报告 §1「总量减少 46% 是因为把 5000 步/1 epoch 缩到 3300 步/1.2 epoch」——归因方向错误**。混料器里 `--steps` 只写入 summary 的 `step_budget`/`epochs_estimate`，**不参与选行**；数据量由 `R = min(avail_tokens/share)` 决定。实测 V24 约束项是 strict_numeric `307,853/0.021 = 14.659M`，V25 约束项仍是 strict_numeric `307,853/0.0391 = 7.873M`（其份额 2.1%→3.91% 翻倍使 R 减半）；总 token 20.85M→11.25M（−46%）来自**份额重配**（V25 把严格数值的份额翻倍），步数是在数据量确定后按 ~1.2 epoch 选的。建议改写。
7. **V27 算术 token 3.54M 的舍入**：精确为 **3,545,890 = 3.546M**，两位小数四舍五入应为 **3.55M**；写 3.54M 属截断。80.0% 的结论不受影响（3.5459+2.5835=6.1294M=80.0%）。
8. **「80%」是 token 位置口径，不是答案 token 口径**：V27 的 arith+logic 只占答案 token 的 **73.23%**（+EOS 73.57%）；域内 logic 占 token 42.15% 但只占域内答案 token 26.32%。V25 算术桶亦是 token 45.02% vs 域内答案 38.57%、总量答案 27.15%。建议在报告表下加口径脚注（§2.5）。
9. **「训练器报告的实际答案 token 份额前八」是 per-tag**：`arith_25k` 行带 `arith_add/mul/sub/div/multi/word` 标签被拆散，故 top8 里没有一条叫 arith_25k；V24/V25 报告的 top8 与训练日志逐字一致、无错，但易被误读为「算术份额只有 10.7%」。建议注明「按 tag 的 top8，按组聚合的算术桶/答案份额见 §2.5」。
10. **V25 报告 §1 引用 `docs/bench/data-audit-20261228.md`**：审计时本地与 002 的 `docs/bench/` 均不存在该文件（本次审计产出在 `.cache/new_expert_work/audit-mixes-results.md`）。建议改为引用本报告或补齐该文档。
11. **本地评测缓存缺件（不是报告错误）**：V24 报告用的 V23 推理 GSM 23/300 来自 002 `v23_reasoning_gsm8k_cn.json.rescored.json`；本地 `.cache/new_expert_work/` 只有旧 `v23_reasoning_gsm8k_cn.json`（18/300）。同类还缺 `v23_reasoning_vertical_lesson_gsm8k_cn.json.rescored.json`（27）、`moe_v23_gsm8k_cn.json.rescored.json`（21）。建议补拉，避免后续引用本地文件时对不上。

### D. 其他发现（不影响结论，供知悉）

12. **V27 建集时被归一化误删 1 条正常算术行**：`计算 (37 + 4) × 8，写出过程。`（答案 328，tag arith_multi）归一化后与 probes `计算 37 × 48`（答案 1776）同为 `计算3748写出过程`，被 V27 的 EvalScreen 判为 `eval_exact` 丢弃（V27 文件实测 0 条该行；且 V27 summary 的 arith_25k `available_rows` 为 24,438，比 V25 的 24,439 少 1，与「该行在 V27 被筛掉」一致；V27 drops 的 `eval_exact 10` 含它）。该行在 V25/V24 保留。属混料器归一化过激（去掉了 `+ × ( )`）；影响 1/45,424 行，可忽略，但若长期用该筛选需修正归一化（保留运算符）。
13. **V24 replay 未完全填满 30%**：english_fmt 组只取到 3,290 行/406,305 tokens（目标 502,628），使 replay=29.68%、domain=70.32%。V24 报告已如实写 70.3%/29.7%，**不是错误**；V25 修复（replay 30.00%），V27 亦然。
14. **probes_v25 → probes_v26 关系**：v25 的 360 条全部包含在 v26（600 行/597 唯一 norm，每科 100）；v26 有 3 行 norm 重复。后续泄漏筛查用 v26 覆盖 v25 即可，但建议先删 v26 内部重复。

---

## 5. 影响评估

1. **混合集结论不受影响**：V25/V27/V24 的 summary 与实测逐项一致（0 不符），V25/V27 的份额、creative、replay、logic_train 声明全部成立；无真实评测泄漏；重复 prompt 0。V27 的「arith+logic=80% of total token」严格成立（79.997%），只是需注明是 token 口径（答案 token 口径 73.2%）。
2. **V25 结论不受影响**：V25 的 610-v2 315、arith 34/198、HardBench 29/90、GSM 38/300、suite 25/76、probes 143/360 全部能在 JSON 中找到且自洽；十一臂表和相对差正确。修正的两处分项错误只在 V25 报告的「其它臂参照行」，不改变 V25 自身任何分数或结论。
3. **V24 报告与 board610-v2 报告的数字结论成立**：仅有过时陈述与统计口径问题（±19.5、v2-v1 差），不影响「V24 325 最高、差异在噪声内」等结论；±19.5 换成 ±24 后，6 题差异仍在噪声内。
4. **对 V27 训练决策**：数据构成满足「算术 46.3% + 逻辑 33.7% = 80% 总量、replay 20% 含 creative 3%」的设计；筛选覆盖 probes_v26/suite_v23/gsm/arith/610 v1，无泄漏；可以按计划训练（是否启动由 lead 决定；本次未触碰 GPU/训练）。

---

## 6. 产物与复现

- 002（只读；仅新增 `/root/_audit/`）：`audit_mixes.py`、`audit_mixes_result.json`（逐文件逐组、重复、泄漏明细）、`audit_mixes.log`、`check_remote.py`、`check_remote_result.json`、`check_collision.py`、`check_collision_result.json`。
- 本地（`.cache/` 已被 `.gitignore` 忽略，未提交）：`.cache/new_expert_work/audit-mixes-results.md`（本报告）、`.cache/new_expert_work/_audit_mixes/` 下的脚本与结果 JSON（`audit_mixes_result.json`、`check_remote_result.json`、`check_collision_result.json`、`eval_integrity.json`）。
- 复算要点：token 口径 `min(len(prompt)+len(answer)+1, 4097)`；答案份额同时给出纯 answer_ids 与训练器 `(answer_ids+1)` 两列；泄漏为 prompt 侧、与混料器同口径（8-gram containment ≥0.90）；评测完整性 104 项检查 0 失败。
- 002 数据/脚本/checkpoint 未被修改；未运行任何 GPU 作业。
