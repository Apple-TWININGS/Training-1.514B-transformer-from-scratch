# V27 logic 数据最终复核报告（rerun2）

- 审计角色：数据审计子智能体（audit-logic）
- 日期：2026-12-28（最终复核；只读；未运行 GPU、未改 002 数据/脚本/checkpoint）
- 对象：新 `logic_train.gated.jsonl`（40,000 行）、新 `reasoning_v27_arith_logic_mix.jsonl`（92,596 行）与 v24/v25/v26 小卷 + 3,761 道评测题
- 临时产物：`%TEMP%\audit_logic_rerun2\`（本地）、`/root/_audit/`（002 仅临时脚本）

## 0. 结论

**放行（GO）**。本轮要求的修复全部复核通过：
- 题干级（`strip_out_suffix` 后）**exact = 0、near@0.9 = 0、near@0.8 = 0**；near@0.7 仅剩 **1 个训练行 / 3 个 probe 对**（`数列 1, 2, 3, 5, 8, ?` vs `数列 1, 1, 2, 3, 5, 8, ?`，v24/v25/v26 `lg-04`，score 0.714，同答案 13）；这是短题干只有 7 个 8-gram（`len(sh)<8`）被生成器 near 门槛跳过造成的，**不是**上一轮的 12 个 exact-stem 问题；
- truth **8,000/8,000 全 8 模型唯一且恰 1 人说真话**（题面 8,000 行均带前提）；
- conditional **4,000/4,000 唯一正确项**，“以上说法都不对”恒假；`只有…才` 0 行；双条件对 0 行；
- syllogism **4,000/4,000 唯一正确项**，多真 0；**定义冲突 78 → 0**（`偶数/能被2整除`、`电动车/用电驱动` 已从 SYL_PAIRS 删除，SYL_PAIRS 19 对）；
- **剩余语法瑕疵 3,513 / 40,000 = 8.78%**（全部为句式/自然度问题，无答案歧义、无定义冲突）；
- 新 V27 mix 的题干级重合：**v26 逻辑仅剩 1 题 `lg-04`（0.714 同答案近邻）**，v26 arith 仍是既有的 `ar3-080`、`ar3-085` 两道同算式；上一轮的 12 个 exact-stem 逻辑行（10 个在 mix）已全部消失；
- 新 V27 mix 与 summary 逐项核对一致：92,596 行 / 7,661,961 tokens / unique prompts 92,596 / logic 32,760 行 / 2,583,481 tokens；logic 可用 40,000 行 / 3,152,994 tokens（与本地重算的 logic_train 总 token 完全一致）。

> 说明：题干级 near@0.7 的 1 行与 lead 初检的“near@0.7 0”差异来自 `len(sh)>=8` 门槛（该行 stem 归一化长度 14 → 7 个 8-gram）。如开训前有 1 分钟，可顺手删掉该行（或把门槛降到 `len(sh)>=4`）；不删也只影响 v26 1 题且是 0.714 的近邻（非 exact、非 ≥0.8），不构成阻塞。

## 1. 文件、hash、规模

| 项目 | 结果 |
|---|---|
| 新 logic_train sha256（002 与本地一致） | `205796e6922497a0725fa6304f692ae16c84d120a279ccc7791db2ad0e982c58`；40,000 行；本地/002 逐字节一致 |
| logic_train tokens（tokenizers 65k，prompt+answer+1/行） | prompt 2,241,768 + answer 871,226 + 40,000 = **3,152,994**；与 V27 summary `available_tokens=3,152,994` 完全一致；prompt mean 56.0 / p95 81 / max 88 tokens |
| 唯一 prompt | 40,000 / 40,000 |
| 新 V27 mix 行数 / 唯一 prompt | **92,596 / 92,596**（无重复） |
| 新 V27 mix tokens（本地重算） | prompt 3,435,398 + answer 4,133,967 + 92,596 = **7,661,961**；summary `tokens_total=7,661,961` 一致 |
| V27 mix 中 logic_train | **32,760 行 / 2,583,481 tokens**（本地按 tag 重算一致；summary 一致） |
| V27 mix domain / replay（summary） | domain 78,184 行 / 6,129,371 tokens（80.0%）；replay 14,412 行 / 1,532,590 tokens（20.0%）；新增 fmt_halluc replay 4,915 行 / 122,602 tokens（占 replay 8%） |
| V27 mix drops（summary） | hard_fail 14、eval_exact 10、dup_prompt 700、replay_eval_near 244、replay_prompt_already_in_domain 111、replay_eval_exact 1 |
| V28 mix | 未在本次复核范围（仅知已重建 79,320 行/3.66M） |

## 2. 机械正确性与语义（全量重跑）

新生成器：`emit()` 先替换后缀，再做 `strip_out_suffix` 题干 exact 去重 + 8-gram near@0.7（`inter/len(sh)>=0.7 or inter/len(es)>=0.7`，`len(sh)>=8` 才筛）；SYL_PAIRS 已删 `偶数/能被2整除`、`电动车/用电驱动` 两组（19 对）。

| 技能 | 总数 | 失败 | 说明 |
|---|---:|---:|---|
| sequence | 5,000 | 0 | pattern 描述重推 + 交叉家族均一致 |
| numerical | 5,000 | 0 | 18 种题型独立公式重算 |
| ordering | 14,000 | 0 | 全序重算；答案格式“所以{名}{问}”一致；`谁年龄最…` 4,706 行；`是谁？` 0 行 |
| truth_teller | 8,000 | 0 | 全部 8 模型唯一且 sum==1；分布仅 `(1,(1,)): 8000`；8,000 行含前提 |
| conditional | 4,000 | 0 | 唯一正确项；`以上说法都不对` 4,000 行恒假；双条件对 0；`只有…才` 0；`只要…就` 1,989 行 / `如果…那么` 2,011 行 |
| syllogism | 4,000 | 0 | 唯一正确项；多真 0；定义冲突 0；`它一定是{b}` 0；`不有/不没有` 0 |

- conditional 类型：affirm_conseq 1,343 / deny_ante 1,328 / deny_conseq 1,329；条件对 24 对；双条件对（偶数/三角形）0 行。
- syllogism 类型：all_is_given_a 809 / all_is_given_b 795 / all_is_given_notb 797 / all_not_given_a 790 / all_not_given_b 809；pair 19 对；bicon 0；`不无色` 196 行。
- 格式：`只输出` 0 行；`请简要写出推理` 40,000 行；数字后缀 10,000 / 字母后缀 30,000；格式与答案类型一致性错误 **0**；answer 含推理 40,000；`答案：X。` 格式错误 0。
- 剩余语法/语义瑕疵 **3,513 / 40,000 = 8.78%**（上一轮 3,568 / 8.9%）：
  - conditional：2,657 行 `X不成立` 句式 + 2,019 行 `一定/一定不+主谓短语` 不自然选项；并集 **3,317 行（8.29%）**；
  - syllogism：**196 行 `不无色`** 双重否定（`所有水都不无色透明` / `这种液体不无色透明`）；
  - truth / ordering / sequence / numerical：**0**；
  - **定义冲突 0**（上一轮 78 行已清零）；答案多解 0；选项重复 0。
- 备注：truth 的 D“没人说真话”与新前提矛盾（死干扰项，从不作答案）；conditional 的 `以“答案：数字/字母”结尾` 为字面占位措辞——均不影响判分，非阻塞。

## 3. 泄漏复核（题干级为准）

题干归一化：`norm` 后按生成器同款 `strip_out_suffix`（去掉末尾 `只输出数字/只输出选项字母/请简要写出推理…答案：数字/字母结尾`）；8-gram；overlap = |A∩B|/min(|A|,|B|)，同时算 eval-containment = |A∩B|/|eval|。

### 3.1 logic_train vs 3,761 道评测题

| 口径 | exact | near@0.9 | near@0.8 | near@0.7 |
|---|---:|---:|---:|---:|
| **题干级**（本轮主口径） | **0 行** | **0** | **0** | **1 行 / 3 对**（overlap；同一行也 3 对 containment 未达 0.7） |
| 全 prompt（参考） | 0 | 0 | 0 | 0 |

- 唯一近邻：训练行 `数列 1, 2, 3, 5, 8, ? 的下一项是多少？…`，与 v24/v25/v26 `lg-04`（`数列 1, 1, 2, 3, 5, 8, ?`，gold 13）overlap **0.714**，同答案；
  - 原因：该训练题干归一化后长度 14 → 只有 **7 个 8-gram**；生成器 near 检查 `if len(sh) >= 8` 直接跳过该行，所以未剔除。其余 39,999 行在题干级 exact/near@0.7/0.8/0.9 全 0。
  - 近邻 **只落在 probes_v24/v25/v26**；`610_v3/tool/supp`、`expert_suite`、`general140`、`arith_holdout`、`gsm8k_cn`、`gsm8k_test` 在 ≥0.7 全 0（全 prompt 与题干级均 0）。
- 上一轮的 12 个 exact-stem 行（24 个 probe 实例）已全部消失（exact 0）；其他 4 个错位同答案近邻行也已不在（除上述 0.714 短题干行）。

### 3.2 新 V27 mix vs v26 小卷（含 suite）

| 口径 | exact | near@0.9 | near@0.8 | near@0.7 |
|---|---:|---:|---:|---:|
| 全 prompt（v26） | 0 | **2**：`ar3-080`、`ar3-085` | + `en2-054`、`en3-088`（英语模板） | + `sf-12`（安全 0.714） |
| **题干级（v26）** | **2**：`ar3-080`、`ar3-085`（arith） | **2**：`ar3-080`、`ar3-085` | + `en2-054`、`en3-088` | + **`lg-04`（0.714，同答案 13）**、`sf-12` |

- **v26 逻辑**：题干级 exact **0**；near@0.9 / @0.8 **0**；near@0.7 仅 `lg-04` 1 题（0.714，同答案 13），对应 §3.1 的短题干行，该行在新 mix 的 `logic_train` 中。上一轮为 10 个 exact-stem + 3 个错位 = 13/100，现已降到 1/100（且非 exact、非 ≥0.8）。
- **v26 arith**：`ar3-080`（57×64→3648）、`ar3-085`（63×89→5607）仍是同算式（全 prompt overlap 1.0；题干级 exact，因 probe 题干含“写出过程”而训练行也有“写出过程”）；来源为 `arith_25k`，非 logic_train；属既有问题，未被本轮 logic 修改影响。若按“题干级”严格口径，这两题是 exact（同算式），会影响 v26 arith 2/100。
- **其他**：`sf-12` 在 @0.7（0.714；非答案匹配）；`en2-054`/`en3-088` 仅 past-tense 模板换词（0.812，非答案泄漏）；suite `r-005` 在全 prompt 口径 1.0 是 47×83 vs 47+8×3 的运算符归一化假阳性。
- 因此，新 V27 mix 对 v26 的“同答案训练副本”从上一轮约 15 题（13 logic + 2 arith）降到 **3 题**：`lg-04`（0.714 近邻）+ `ar3-080`、`ar3-085`（同算式）。v26 逻辑评测基本恢复干净（99/100 无 ≥0.7 重合）。

## 4. 剩余问题清单（均非阻塞）

| 优先级 | 问题 | 影响 | 建议 |
|---|---|---:|---|
| P3（可选，开训前 1 分钟可做） | 短题干行 `数列 1, 2, 3, 5, 8, ?` 绕过 `len(sh)>=8` near 门槛，仍与 `lg-04` 同答案近邻 0.714 | 1 行 / v26 1 题 | 从 logic_train 删除该行（或 `len(sh)>=4` 后再筛）并重建 mix；若来不及，可接受（非 exact、非 ≥0.8）。 |
| P2（既有，非 logic） | `ar3-080`/`ar3-085` 同算式行在 V27 mix（来自 arith_25k） | v26 arith 2/100 | 可选：对算术表达式做规范化去重（`57×64` 等），或评估 v26 arith 时扣除这 2 题。 |
| P2（语法噪声） | conditional 2,657 行 `X不成立` 句式 + 2,019 行主谓短语选项（并集 3,317 行）；syllogism 196 行 `不无色` | 3,513/40,000（8.78%） | 不影响答案唯一性；后续版本可做模板改写（保留动词短语搭配，或 `不无色→不是无色透明`）。 |
| 备注 | truth D“没人说真话”与新前提矛盾（死干扰项）；题面“答案：数字/字母”为字面占位措辞 | 不影响判分 | 可读性整理，非阻塞。 |
| 范围 | V28 mix 未审（仅 lead 告知 79,320 行/3.66M） | — | 如需 V28 结论另审。 |

已全部通过：truth 全 8 模型唯一 + 恰 1 真；conditional/syllogism 唯一正确项、无定义冲突；sequence/numerical/ordering 全量 0 错；格式冲突 0；题干级 exact 0、near@0.9/0.8 0；logic_train 对 610/suite/general140/arith/gsm 无 ≥0.7 重合。

## 5. 放行结论

**放行（GO）**。从数据质量与泄漏角度，本轮修复解决了上一轮的 P0（12 个 exact-stem 训练行；新 mix 覆盖 13 个 v26 逻辑题）与 P1（78 行 syllogism 定义冲突），truth/conditional/syllogism/格式/ordering 全量通过；题干级 exact=0、near@0.9/@0.8=0，v26 逻辑仅余 1 题 0.714 短题干近邻（可在开训前顺手删除该 1 行），v26 arith 仍余 2 题既有同算式。剩余 8.78% 语法噪声不影响答案键与训练可用性。建议按计划在 V26 评测管线后启动 V27 训练；若时间允许，删掉 `数列 1, 2, 3, 5, 8, ?` 这一行并重建 mix 可把 v26 逻辑也做到 100/100 无 ≥0.7 重合。

---

## 附录：复核产物

- 本地 `%TEMP%\audit_logic_rerun2\`：`semantics.py` → `logic_train_audit.json`；`leak_stem.py` → `leak_logic.json`；`mix_scan.py` → `mix_audit.json`；`v27_mix_new.jsonl`（38.2MB 临时）与评测文件/tokenizer 临时副本。
- 002 `/root/_audit/`：本轮未新增写入（仅读取远端 hash/summary 与下载 mix）。
- 关键原始数字：新 logic sha256 `205796e6…`；logic_train 3,152,994 tokens；V27 mix 92,596 行 / 7,661,961 tokens / logic 32,760 行 / 2,583,481 tokens。
