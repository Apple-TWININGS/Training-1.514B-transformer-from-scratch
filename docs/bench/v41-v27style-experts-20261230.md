# V41：V27-2x 量级的 raw-base 全参专家（math / tool_code / mt_en_clean）—— 进行中

日期：2026-12-30（内部实验；math/tool 已完成，mt_en 待跑；math 不发布）

> 用户决策：V40 的 6–7M token / 1500–1700 步 raw-base 臂太薄，和 base 差别不会大；要按 **V27-2x** 那种规模（约 15M token、约 1 epoch、几千步）从 raw base 训练，才可能造出强专家。
> 同时：**610 总分只作监控，不能因总分下降判死专家路线**；主指标是目标专项（WMT23 COMET / GSM·arith·math_extra / BFCL / IFEval）与对应分维。用户明确只要英语，610 改为 **v3en**（610 题，6 道印尼语翻译替换为英语题，不减少题量）。

## 0. V40 停止与 V41 启动

- V40 raw-base 薄数据臂（mt_en 2.08M/1600、math 6.07M/1500、tool 6.91M/1700）在 07:45 启动，07:48 按用户“不建议这么训练”停止，未产出 checkpoint。
- V41 于 07:50 首次启动；因数据审计发现重复后停止，重建去重 mix，**07:54:43 重新开训 math**。

## 1. V41 数据（已重建并审计）

构建脚本：`ops/sft/_build_v41_large_mixes.py`（math/tool）；`ops/sft/_build_v41_mt_en_clean.py` + `_build_v33_mix.py`（mt 精重建）。
审计脚本：`ops/eval/_audit_v41_data.py`；审计输出 `/root/_dl/v41_data_audit.json`。

| 臂 | 数据 | 行 / 估计 token | 训练 | 去重 / 审计 |
|---|---|---|---:|---|
| math | V27-2x 完整 mix（15.27M）+ UltraData Math think（2.77M） | 173,181 / ~18.0M | raw base，4500 步，lr 1e-6，warmup 150 | **重复 261 条（GSM8K vs Math think；冲突答案）已删**；现 0 重复，0 eval 命中 |
| tool_code | V32 完整 mix（20.40M）+ UltraData Code think（6.28M） | 101,201 / ~26.7M | raw base，6500 步，lr 1e-6，warmup 150 | 0 重复，0 eval 命中 |
| mt_en_clean | **精重建**：V33 真实 zh↔en 1.34M、V31 翻译 5.0M、V28 English 2.92M、V34 English patch（去重后） | domain 8.99M + replay 3.17M = 12.16M / 180,120 行 | raw base，3300 步（≈1.11 epoch），lr 1e-6，warmup 150 | 0 重复，0 eval 命中；丢弃 73 条含“印尼”的旧数据；**不再用 V31 English-v31 9.58M 大杂烩，也不再物理重复 V33 ×3** |

### 1.1 为什么 mt_en 要精重建

- V33 真平行只有 1.34M token；直接把它和 13M 的 V31 English 混合会稀释真实翻译，用户担心“会塌”。
- clean 版本按源优先级精确去重：V33 real > V31 translation > V28 English > V34 English；领域 token 份额约 8.99M，其中翻译/V31 翻译/English 混合，**28% SFT-10.2 replay**，并排除所有“印尼”旧数据。
- 仍不是“真实平行数据达到 15M”：中文↔英文真实平行只有 1.34M；V31 翻译是业务/合同/技术中英合成句（5.0M）。**mt_en 的结论要分开报：WMT23 COMET（真实翻译）与 610 English/翻译；合成数据补量不能被当作真实翻译提升。**
- 训练 3300 步 ≈1.11 epoch（不是 4500 步；去重后 12.16M）。

### 1.2 eval 污染审计口径

`_audit_v41_data.py` 使用项目既有字符 8-gram 筛查（threshold 0.90）+ 归一化精确匹配；eval 池包含 610 core（470）、tool/supp（含旧 Indonesian 题）、IFEval-541、CMMLU、GSM8K-1319、ASDiv-500、DeepMind-500、**610-v3en 的 610 题**与 BFCL-400 question；**不含 probes/expert suite/HardBench、WMT23**（源 mix 构建时已做过相应筛查；报告时注明，避免过度声明）。三份 V41 mix 结果均为 **0 eval hits**。

## 2. 训练与评测计划

- 队列：`ops/eval/_v41_math_tool_queue.sh`（math → tool）运行中。原计划 tool 后跑 mt_en_clean、再跑 V31b；**10:09 为优先 V42-GSM，终止了 mt_en_clean / V31b 的等待进程**，待 V42（及可能的 GRPO pilot）结束后重启。
- 评测：**610-v3en**（610 题，主监控）+ 目标专项：
  - math：GSM8K-100、arith holdout、math_extra holdout；
  - tool：BFCL-400；
  - mt_en：WMT23 COMET-22（同次与 V33-DPO2、V39 mt_en 对照）；
  - 同时看 610 分维，但不以 610 总分单独判死专家。
- **V31b aux-free bias**：已实现并排队在 V41 之后（`ops/eval/_v31b_auxfree_queue.sh`）。V31a 拓扑不变（V29 anchor always-on + 5 routed MLP top-1），只加 DeepSeek-V3 式 selection bias（不影响 gate value）：每步 `bias += γ·sign(1/5 − load)`，γ=0.002；日志每 100 步记录 loss、route load entropy、gate entropy、CV、max/min、dead、bias mean/max；6000 步后跑 610-v2 与 V31a（325）/anchor（330）对照。

## 3. 当前状态（10:15）

- V41 math：**完成**（07:54:43→09:05:11，4500 步；末 loss 0.8307；2,605 答案 tok/s）。结果见 §4.1。
- V41 tool：**完成**（09:24:39→11:06:12，6500 步；末 loss 1.2000；2,065 答案 tok/s）；610-v3en **344/610**、BFCL-400 **262/400 = 65.5%**。结果见 §4.2。
- V41 mt_en_clean / V31b：尚未训练；等待进程已于 10:09 终止，V42 结束后重启。
- **发布结论**：V41 math **不按 Math 发布**（用户认为 math 也不强；math_extra 11/198 低于 base 27）。已另行发布综合版 **SFT-Soup-from-scratch**（`v38_soup_v28_replace`；610-v3en 354 vs base 334），详见 [SFT-Soup 发布报告](sft-soup-release-20261230.md)。主 repo SFT-10.2 final 未动。

## 4. 结果

### 4.1 V41 math（`reasoning_v41_math_v27style.pt`，raw base）

- 数据：V27-2x mix + UltraData Math think；去重后 173,181 行，约 18.0M token；4500 步 ≈1.02 epoch；lr 1e-6、warmup 150。
- 训练：07:54:43→09:05:11（约 70.5 分钟），末 loss **0.8307**，2,605 答案 tok/s。
- **610-v3en：335/610（54.9%）**；分维：agent 40、code 4、creative 13、english **34**、eq 17、fmt 19、halluc 2、knowledge 81、reasoning **33**/82、safety 53、translation 39。
- **arith holdout：65/198（32.8%）**（base 27、V27-2x 67、V39 math 14）——add 12、sub 8、mul 14、div 4、multi 13、word 14。**这是目前最接近 V27-2x 算术专项的一次 raw-base 复现。**
- **GSM8K-100：15/100**（base 11；V27-2x 未测同口径）；**math_extra：11/198**（base 27；代数/几何/单位仍弱，尤其 unit 1/66）。
- 解读：V27-2x 规模的数据量确实把 arithmetic/GSM/reasoning 拉起来了；但 math_extra（代数/几何/单位）没有起来，不能叫全面数学专家。610 只作监控；目标专项的算术提升是实质性的。
- 对照：V39 math（SFT-10.2 init、6.07M/1500 步）arith 14/198 → V41（raw base、18M/4500 步）arith **65/198**；说明“数据量+训练量+raw base”比薄数据 SFT 成功，支持用户判断。

### 4.2 V41 tool_code / mt_en_clean / V31b

#### V41 tool_code（`reasoning_v41_tool_v27style.pt`，raw base）

- 数据：完整 V32 mix 20.40M + UltraData Code think 6.28M → 101,201 行 / ~26.7M token；6500 步 ≈1 epoch；0 重复 / 0 eval hits。
- 训练：09:24:39→11:06:12（约 101.6 分钟），6500 步，末 loss **1.2000**，2,065 答案 tok/s；lr 1e-6、warmup 150。
- **610-v3en：344/610（56.4%）**（base 334、V41 math 335）；分维：agent **44**、code **9/25**、creative 14、english 33、eq 17、fmt 20、halluc 2、knowledge 83、reasoning 32、safety 51、translation 39。code 分维明显高于 base 的 2/25；agent 44 vs base 48。
- **BFCL-400：262/400 = 65.5%**（V32 265/400=66.25%、V39 tool 265/400=66.25%；基本持平但未超过）。BFCL-100 未单独跑 V41 臂。
- 解读：V41 tool 是目前 610 上高于 base 的少数 raw-base 臂（+10），code 分维提升最明显；但 BFCL 未超过 V32/V39，不能称为新的 agent/tool 专家，只能算可用的代码/工具候选。610 分维 agent 44 仍低于 base 48；V31b 与 mt_en 未跑。
- 归档：本地 `.cache/v41_results/`（610 score/answers、BFCL-400 jsonl、训练与队列日志）；远端 `/root/autodl-tmp/eval/board/v41_tool_v27style_610v3en*`、`/root/autodl-tmp/eval/v41/v41_tool_v27style_bfcl400.jsonl`。

#### V41 mt_en_clean / V31b

- **V41 mt_en_clean 已训练并评 610-v3en**：数据 12.16M（V33 real 1.34M + V31 translation 5.0M + V28 English 2.92M + V34 patch；domain 8.99M + replay 3.17M = 72/28），raw 233k base，3300 步（≈1.11 epoch），lr 1e-6、warmup150；15:50:42→16:42:53，末 loss **1.0926**，2,138 答案 tok/s；ckpt `/root/autodl-tmp/experts_v23/reasoning_v41_mt_en_clean.pt`（6.05GB）。
  - **610-v3en：327/610（53.6%）**，低于 base 334 / SFT-Soup 354；分维：agent 37、code 4、creative 14、english 26、eq 15、fmt 16、halluc 2、knowledge 85、reasoning 30、safety 52、**translation 46/50**。翻译维明显高于 base（40/50），但 agent/english/fmt/reasoning 拖低总分。按用户口径，610 总分只作监控，翻译专项看 translation 与 WMT COMET。
  - 610 答卷/分数：`/root/autodl-tmp/eval/board/v41_mt_en_clean_610v3en.jsonl`、`_score.json`；WMT23 生成 `/root/autodl-tmp/eval/wmt23/v41_mt_en_clean.jsonl`，COMET（200 方向，16:52:44 完成）：**0.6771**（en2zh 0.7140 / zh2en 0.6402；chrF 18.89 / 32.06；BLEU 19.23 / 9.68）。对比 V33-DPO2 **0.7385**、V39 mt_en 0.7192 → **V41 mt_en 是负结果**；610 translation 46/50 的高规则分没有转化为 COMET，说明 610 translation 维只能作监控，真实翻译仍以 WMT23 COMET 为准。mt_en 不发布、不作为翻译专家候选。
  - 结果文件：`/root/autodl-tmp/eval/v41/wmt23_v41_mt_en_clean_scores.json`。
  - **翻译口径审计**：610 translation 46/50 是 rule-v5 关键词分；严格语义判 36/50（base 25、SFT-Soup 33），12 条 rule-pass 语义失败、2 条 rule-fail 语义通过；WMT23 200 条与 V33/V39/base 完全同题同参考（sha1 27fc110df43a5a97），V41 有 24 条空输出（V33-DPO2 2、V39 11、base 31）；**即使去掉空输出，V41 的 chrF/BLEU 仍低于 V33-DPO2/V39**。故 0.6771 是模型真实退化，不是判分方向/参考/prompt/COMET 脚本 bug。审计：[v41-mt-translation-audit-20261230.md](v41-mt-translation-audit-20261230.md)。
  - **V31b**：旧 MLP-only bias 检查已让路；尚未跑，等 V44/V46 后再补。V31a 610-v2 325，anchor 330。

#### V41b：空输出修复重训（2026-12-30，进行中）

根据 [V41 翻译审计](v41-mt-translation-audit-20261230.md) §5，V41 的 24/200 空输出不是 WMT23 脚本问题，证据指向 raw-base 起点 + 62,821 行 `english_syn` 单字母 MCQ（55,634 行答案 <5 字）+ 无 DPO；同时 V39 的实验说明翻译再混英语也会掉。V41b 因此做了三处改动：

1. **init**：从 V33-DPO2（`reasoning_v33_mt_dpo2.pt`，WMT23 COMET 0.7385、仅 2/200 空）起步，而不是 raw base；引入已训练 + 已 DPO 的翻译起点。
2. **纯翻译数据**：`v41b_mt_pure_domain.jsonl` 只保留 `translation_v33` 25,217 行 + `english_v31` 60,168 行 + `translation` 323 行；删除 `english_syn` 62,821、英文 vocab 2,574、grammar 1,921、QA 1,366、English patch/explain 697 行及 answer<5 字 57 行。再按 28% 加 SFT-10.2 replay（`_build_v33_mix.py` 的 eval 筛查），得到 `v41b_mt_pure_mix.jsonl`：**106,499 行 / 8.85M token**（domain 85,692 / 6.39M，replay 20,807 / 2.47M，domain share 72.2%）；答案 token 中 english_v31 47.4%、translation_v33 12.3%，`english_syn`/vocab/grammar 均为 0。
3. **短低 lr 校准**：init DPO2，1200 步（0.56 epoch）、lr 2e-7、warmup 80、pack1×4096、seed 1337；目标不是从零重学翻译，而是清掉 EOS 校准问题并保持 DPO 的翻译质量。队列 `_v41b_mt_pure_queue.sh`，在 V45 top-1 之后、V31b 之前启动（V44c 修复后重新接线）；评测 610-v3en + WMT23-200（空输出计数 + COMET，对照 DPO2/V41/V39）。

状态：数据与队列已就绪，等待 GPU。若 V41b 空输出仍高，下一步应直接做 DPO/EOS 校准变量，而不是再改 610 规则分。结果将补到 V41 报告/HANDOFF。

### 4.3 GSM8K 格式/抽取审计（V41 math，GSM8K-100）

- V41 math GSM8K-100 **15/100**；85 道错题中仅 **10** 道 gold 数字出现在 raw 输出任何位置，**77** 道包含 `####`。V38 soup GSM8K-100 22/100；78 道错题中仅 **9** 道 gold 出现在 raw、26 道有 `####`。
- 结论：主要不是“答案已算对但被抽取漏掉”的格式冤案，而是推理/计算错误（如 Janet ducks gold 18 / pred 288、robe gold 3 / pred 4、house gold 70000 / pred 95000）。因此 V42-GSM 先做 SFT 打底；只有 SFT 有真实提升且组内有正确/错误差异时才考虑 GRPO。
