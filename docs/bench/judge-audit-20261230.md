# 610-v3 判据审计：base vs V39 单专家（2026-12-30）

> 用户要求：单专家低于 base 不太正常，看看是不是判据问题。
> 结论：**判据确有噪声/假阴性，但“低于 base”不能全归因于判据，也不能只看 610 总分判死专家。**
> 610 总分只作监控；专家要看目标专项（WMT23 COMET、GSM/arith、BFCL、IFEval）和对应分维。

## 1. 对齐检查

- base：`.cache/new_expert_work/semantic/answers_v3/base_sft102_610v3.jsonl`；V39 三臂：`.cache/v39_results/v39_*_610v3.jsonl`。
- 四份答卷均为 610 条、唯一键 610；与 `bench(v3)` 的 610 题 **题面 100% 一致**（`q` mismatch 0），base/V39 之间题面也 100% 一致；没有发现“给了不同的 610 版本”或答案错位。
- 用同一 `_board610_score.py`（judge v5.6+patch+key1123b）重判：base **333**、mt_en **317**、math_cot **324**、tool_code **335**，与已记录总分完全复现。
- 所以 base 较低 **不是**由题面/行序/判分版本不一致造成。

## 2. 判据问题：确实有

### 2.1 “回声（抄题面）”假阴性

规则把一些完整但短的正确答案误判为“回声（抄题面）”。典型：

- `What is the chemical symbol for gold?` → `The chemical symbol for gold is Au.`（正确，判错）。
- `What is the time complexity of binary search?` → `The time complexity of binary search is O(log n).`（正确，判错）。
- `What is the comparative form of 'little'?` → `The comparative form of 'little' is 'less'.`（正确，判错）。
- `Which word is an adverb...` → `The adverb 'softly' is an adverb...`（正确，判错；base 也有同类误杀）。

合计 echo 判失败：base 5、mt_en 9、math_cot 4、tool_code 4；其中**可人工确认的明显误杀**约 base 1、mt_en 3、math_cot 1、tool_code 1（其余是真·截断/只复述题面/重复选项）。按这个粗略修正：base≈334、mt_en≈320、math_cot≈325、tool_code≈336。**缺口仍在**（mt_en 仍明显低于 base；只有 tool_code 接近/略高于 base）。所以 echo 只是判据噪声，不是唯一原因。

### 2.2 base 的假阳性/关键词偏置

- 610 translation 的印尼语题里，base 给出长段不相关印尼语（例如税收/PPN 文本）却因命中若干关键词通过；mt_en 给出更短的回答反而不过。**关键词规则会奖励堆词/长答案**，不能当事实/翻译质量的唯一依据。
- 英文题里，base 的短答（有的本身是错答）常比完整句更容易通过；V39 单专家用完整句/中文回答时更易触发“回声”或“缺英文关键词”。这会被规则误伤。
- 这些噪声与 610-v3 里的 **6 道印尼语翻译题**（supp 2191-2195, 2198）叠加，进一步把 610 translation 的规则分变得很吵。用户已明确只测英语：新增 `v3en`（610-v3 的 6 道印尼语题替换成 6 道英语翻译题，总数仍 610；替换项见 `docs/bench/translation_en_replace6.jsonl`，为内部题，非官方新基准）。**今后主榜用 610-v3en**；610-v3 只作历史对照。

### 2.3 去掉 6 道印尼语（604 题）对照

| 模型 | 610 官方 | 604 no-ind | 其中 translation/44 | agent | english |
|---|---:|---:|---:|---:|---:|
| base | 333 | 330 | 37 | 48 | 31 |
| mt_en | 317 | 316 | 39 | 35 | 26 |
| math_cot | 324 | 323 | 34 | 49 | 25 |
| tool_code | 335 | 333 | 34 | 45 | 31 |

- mt_en 的英语翻译专项其实 **39/44 > base 37/44**，但仍被 agent 35（base 48）、English 26（base 31）、fmt 15（base 20）拖低总分；这不是“判据把翻译判错了”能解释的。
- tool_code 604 题 333 > base 330；610 官方 335 > base 333；所以“单专家都低于 base”本身就不成立——tool/code 臂高于 base，只是低于 V32 的 337。
- 610 的题量噪声本来就大；±6–16 题的差异不能被当成“专家失败”的强证据。**真正判死的是目标专项指标**：mt_en 的 WMT23 COMET 0.7192 vs V33-DPO2 0.7385；math_cot 的 arith 14/198 vs base 27、math_extra 19/198 vs base 27；tool_code BFCL 66.25% 与 V32 持平。

## 3. 结论与后续口径

1. **判据问题成立**：echo 假阴性、翻译关键词假阳性、base 短答偏置都存在；610 翻译/English 规则分不适合作唯一判据。
2. **但不能据此翻案**：修正明显 echo 误杀后，mt_en/math_cot 仍然低于 base；target metrics 也显示退化。610 总分下降对专家来说可以是正常的（用户正确指出），所以**以后不因 610 总分下降就判死**，而看：WMT23 COMET / GSM/arith/math_extra / BFCL / IFEval + 610 对应分维。
3. **新主榜**：610-v3en（610 题，英语翻译替换 6 题）；610-v3/no-ind 只作历史对照。
4. 后续若要更严谨，可做：v7 修复 echo 规则（仅当答案几乎整段等于题面才判 echo）、翻译改用 COMET/语义判、人工抽检固定样本。当前不修改官方 judge，仅记录审计。

## 4. 复现

- V39 答卷/分数：`.cache/v39_results/`（本地归档）；base 答卷：`.cache/new_expert_work/semantic/answers_v3/base_sft102_610v3.jsonl`。
- 评分：`python ops/eval/_board610_score.py --answers ... --bench-version v3`；no-ind：`python ops/eval/_board610_noind.py --answers ... --bench-version v3 --json`。
- v3en：`python ops/eval/_board610_run.py --bench-version v3en` / `_board610_score.py --bench-version v3en`（替换文件 `docs/bench/translation_en_replace6.jsonl`）。
