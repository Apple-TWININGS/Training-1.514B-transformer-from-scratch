# V41：V27-2x 量级的 raw-base 全参专家（math / tool_code / mt_en_clean）—— 进行中

日期：2026-12-30（内部实验，未发布；结果待补）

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

- 队列：`ops/eval/_v41_math_tool_queue.sh`（math → tool）正在跑；`ops/eval/_v41_mt_en_clean_queue.sh` 等 math/tool 结束后跑 mt_en_clean。
- 评测：**610-v3en**（610 题，主监控）+ 目标专项：
  - math：GSM8K-100、arith holdout、math_extra holdout；
  - tool：BFCL-400；
  - mt_en：WMT23 COMET-22（同次与 V33-DPO2、V39 mt_en 对照）；
  - 同时看 610 分维，但不以 610 总分单独判死专家。
- **V31b aux-free bias**：已实现并排队在 V41 之后（`ops/eval/_v31b_auxfree_queue.sh`）。V31a 拓扑不变（V29 anchor always-on + 5 routed MLP top-1），只加 DeepSeek-V3 式 selection bias（不影响 gate value）：每步 `bias += γ·sign(1/5 − load)`，γ=0.002；日志每 100 步记录 loss、route load entropy、gate entropy、CV、max/min、dead、bias mean/max；6000 步后跑 610-v2 与 V31a（325）/anchor（330）对照。

## 3. 当前状态（07:59）

- V41 math：4500 步训练中（07:54:43 开始；07:58:51 step 200/4500 loss 0.9887）。
- V41 tool：排队；V41 mt_en_clean：等 math/tool 完成后启动。
- V31b aux-free：等 V41 mt_en_clean 完成后启动。
- 结果与最终发布选择待补。

## 4. 结果（待补）
