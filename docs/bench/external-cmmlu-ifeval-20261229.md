# 外部基准小卷：CMMLU-150 / IFEval-150（2026-12-29）

> 口径：官方公开基准的**固定小样本子集**（非自造题）。本报告记录 4 个模型在 Panel A（CMMLU + IFEval）上的结果（2026-12-29 晚追加 V38 soup_v28_replace）；Panel B（BFCL-100 + GSM8K-100）已在同批模型上跑完，见 [Panel B 报告](external-gsm8k-bfcl-20261229.md)。

## 0. 摘要

| 模型 | CMMLU-150 准确率 | IFEval strict（prompt 全满足） | IFEval loose（prompt 全满足） |
|---|---:|---:|---:|
| base SFT-10.2 | 30/150 = **20.0%** | 9/150 = **6.0%** | 13/150 = **8.67%** |
| V37 soup_all | 30/150 = **20.0%** | 14/150 = **9.33%** | 17/150 = **11.33%** |
| V38 soup_v32_20_v28（V32 .20、V28 .10） | 32/150 = **21.33%** | 12/150 = **8.0%** | 13/150 = **8.67%** |
| V38 soup_v28_replace（V28 替换 V34，同 0.12 权重） | 32/150 = **21.33%** | 17/150 = **11.33%** | 17/150 = **11.33%** |

- **两套外部尺子对当前 1.5B 都靠地板**：CMMLU 20–21.3% 接近/低于 25% 随机；IFEval strict 只有 6–11.3%。能看绝对水平，但**对 soup 细粒度选型信号有限**（CMMLU 顶部与底部差 2 题 = 1.3pp；IFEval strict 顶部与底部差 8 题）。
- 结论与内部 610-v3 / general140_v25 方向一致：v28_replace 在 IFEval strict 上最好（17/150；soup_all 14、base 9），CMMLU 与高 V32+V28 并列最高（32/150；base 30）；高 V32+V28 的 IFEval 反而低于 soup_all。**不做显著性宣称**，不据此改选主候选（内部综合点估计最好仍是 V38 soup_v28_replace 351；soup_all 350）。
- **Panel B 已跑**（同批 base / soup_all / 高 V32+V28 / v28_replace）：GSM8K-100 11% / 21% / 21% / 22%；BFCL-100 61% / 69% / 70% / 69%。BFCL 对 base 有区分度、GSM8K 仍偏低；详见 [Panel B 报告](external-gsm8k-bfcl-20261229.md)。

## 1. 数据来源与固定抽样（官方题，未改写）

资产在 [docs/bench/external_small/](external_small/)，生成器 [ops/bench/_build_external_small.py](../../ops/bench/_build_external_small.py)，来源哈希与抽样清单见 [manifest.json](external_small/manifest.json)。

- **CMMLU-150**：CMMLU **v1.0.1 官方 test**（67 科）。每科 2 题，另 16 科 3 题，共 150 题（`seed=20261229`；每科固定 `f"{seed}:{subject}"` 抽样、按原顺序，74 题中 16 科多 1 题）。源 zip SHA-256 `22ecf70b…c672a6`。
- **IFEval-150**：官方 541 题（Google Research `instruction_following_eval` 原始 prompt）。固定种子 `20261229` 分层抽样 150 题，**覆盖全部 25 个 instruction type**（每类至少 6 题；`coverage` 见 manifest）。源文件 SHA-256 `67ffeee0…f4b53d49`。
- 另有 **GSM8K-100**（官方 test 前 100，`gsm8k_100.jsonl`）与 **BFCL-100**（官方 v3 simple 前 100 的 id，`bfcl_100_ids.json`），已作为 Panel B 在同批 4 个模型上跑完，见 [Panel B 报告](external-gsm8k-bfcl-20261229.md)。
- 题目文本全部来自官方文件，**没有自造题、没有改写 prompt 内容**；只做固定子集切分。

## 2. 运行与评分协议

- 机器 002（AutoDL，A800 80GB，GPU 独占/空闲）；加载器 `ops/eval/_eval610.py` 的 `build(ckpt)`；tokenizer `/root/autodl-tmp/tokenizer65k/tokenizer.json`；`EVAL_DTYPE=bf16`（若 fp32 会 OOM，bf16 是正式口径，不是精度对比）、greedy argmax、单样本、**无 chat template**。
- 四个 checkpoint：base `/root/autodl-tmp/ckpt_sft_v102_full.pt`；V37 `/root/autodl-tmp/quality_new_experts/v37_merge/v37_soup_all.pt`；V38 `/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v32_20_v28.pt`；v28_replace `/root/autodl-tmp/quality_new_experts/v38_merge/v38_soup_v28_replace.pt`。
- 生成脚本 [ops/eval/_external_small_run.py](../../ops/eval/_external_small_run.py)，评分脚本 [ops/eval/_score_external_small.py](../../ops/eval/_score_external_small.py)。
- **CMMLU**：项目既有 0-shot 中文 prompt（英文 subject 文件名作为 `topic`）：“以下是关于{topic}的单项选择题，请直接给出正确答案的选项。题目：{q} A. … D. … 答案：”；`max_new=8`；预测抽取 = response 大写后**第一个 A–D 字符**（与项目早期 CMMLU runner 同规则）。
- **IFEval**：原始 prompt 逐字不变；自适应 `max_new` 预算：默认 384、按显式长度/频次约束上浮、上限 1280（与 2026-12-21 全量 IFEval 报告同一预算规则）；评分用**未修改的官方 evaluator**（`ops/eval/external_ifeval_bbh/official_ifeval/`），报告 `strict` 与 `loose` 的 **prompt-level** 全满足率，并附 instruction-level。
- 本地复现评分需 `PYTHONUTF8=1`（官方 evaluator 默认 GBK 会报错），NLTK 数据在 `.cache/external_ifeval_bbh/nltk_data`。

## 3. 结果明细

### 3.1 IFEval-150

| 模型 | strict prompt 全对 | strict instruction | loose prompt 全对 | loose instruction |
|---|---:|---:|---:|---:|
| base SFT-10.2 | 9/150 = 6.0% | 21/229 = 9.17% | 13/150 = 8.67% | 25/229 = 10.92% |
| V37 soup_all | 14/150 = 9.33% | 31/229 = 13.54% | 17/150 = 11.33% | 35/229 = 15.28% |
| V38 soup_v32_20_v28 | 12/150 = 8.0% | 30/229 = 13.10% | 13/150 = 8.67% | 32/229 = 13.97% |
| V38 soup_v28_replace | 17/150 = 11.33% | 35/229 = 15.28% | 17/150 = 11.33% | 36/229 = 15.72% |

生成绩效（150 条）：

| 模型 | 生成 token 合计 | 中位 | 最大 | finish=eos / length | 空回复（0 token） |
|---|---:|---:|---:|---:|---:|
| base | 27,814 | 83 | 1,074 | 96 / 54 | 48（32.0%） |
| V37 soup_all | 32,110 | 149.5 | 1,144 | 88 / 62 | 42（28.0%） |
| V38 | 31,694 | 111.5 | 1,280 | 86 / 64 | 43（28.7%） |
| V38 soup_v28_replace | 31,108 | 171 | 826 | 87 / 63 | 44（29.3%） |

- **空回复（模型第一步就 EOS）是第一大低分因素**：约占 28–32%，这些条目在官方 strict/loose 下必然全约束失败；其余主要是格式/长度/频次约束没做到。
- 分类型（tier1）四模型几乎都未过：`startend:quotation`、`startend:end_checker`、`length_constraints:nth_paragraph_first_word`、`detectable_content:postscript`、`language:response_language` 等多类为 0；相对有得分的是 `detectable_format:number_highlighted_sections`（V37 6/13 strict）、`length_constraints:number_sentences`（V37 5/14）、`punctuation:no_comma`（3/16）等。逐类 `by_type` 在 summary JSON 中。
- 不把此前 V16 全量 541 的 strict 49/541=9.06%（另一模型、另一规模）与本小卷直接比较；只作量级参考。
- 同样，strict 通过不等于回复有实际帮助（官方 evaluator 不判事实/质量；见 `external-ifeval-bbh-20261221.md` 的样例与 caveat）。

### 3.2 CMMLU-150

| 模型 | 正确 | 预测分布 A/B/C/D |
|---|---:|---|
| base SFT-10.2 | 30/150 = 20.0% | 18 / 23 / **84** / 25 |
| V37 soup_all | 30/150 = 20.0% | 23 / 20 / **73** / 34 |
| V38 | 32/150 = 21.33% | 21 / 21 / **74** / 34 |
| V38 soup_v28_replace | 32/150 = 21.33% | 21 / 20 / **79** / 30 |

- 四模型都明显偏向选 **C**（73–84/150），与 25% 随机的均匀分布相差很大，说明有选项偏置；`max_new=8` 下 base 的 150 条、soup 的 142 条都生成到 token 上限（模型在字母后继续解释），首字符抽取会把解释里的字母也纳入，规则较粗——这是既有 0-shot 口径的已知噪声，本轮未改口径。
- 67 科每科仅 2–3 题，**单科不可比**；只报总准确率，不做科目结论。分科明细在 summary JSON。
- CMMLU 20–21.3% 对这次 4 个模型而言**区分度只有 2–3 题**，不足以支撑 soup 选型；仅作绝对水平记录。

## 4. Caveat（必须随数字一起引用）

1. **小样本、固定子集**：CMMLU-150（67 科×2–3 题）、IFEval-150（25 类×6–13 题）不是全量官方成绩，不能与榜单或此前全量结果互比；差异 2–5 题不构成任何稳定性/显著性结论。
2. **两套尺子都靠地板**：CMMLU 近/低于随机（且预测偏 C）；IFEval strict 6–11.3%，空回复占 28–32%。对 soup 细粒度选型信号弱，选主候选以内部 610-v3 / general140_v25 为准。
3. **IFEval 生成协议**：bf16 greedy、无 chat template、自适应预算默认 384/上限 1280（非 uniform 1280），与历史 full-541 报告同规则，但仍不等于官方默认生成设置。
4. **CMMLU 抽取规则**：取首个 A–D 字符，解释文本可能误抽；8 token 上限偏短。未改用 LLM 判分/二次抽取。
5. **无显著性宣称**；未做官方题与训练混合集的逐条污染审计（仅记录来源哈希与固定抽样），不排除间接暴露。

## 5. Panel B（BFCL-100 + GSM8K-100，已完成）

- 结果（同批 base / V37 soup_all / V38 soup_v32_20_v28 / v28_replace）：**GSM8K-100 11/21/21/22**（11%/21%/21%/22%）；**BFCL-100 61/69/70/69**（61%/69%/70%/69%）。方法、分项、caveat 与复现见 [Panel B 报告](external-gsm8k-bfcl-20261229.md)。
- 结论：BFCL 对 soup 有区分度（+8/+9 题，parse_ok 88→96、函数名 86→96），GSM8K 两个 soup 都 21%、v28_replace 22% 仍偏低；均不做显著性宣称、不据此改选主候选（内部 610-v3 当前点估计最好仍是 V38 soup_v28_replace 351；soup_all 350）。

## 6. 产物与复现

- 题目/清单（已入库）：[docs/bench/external_small/](external_small/)（`cmmlu_150.jsonl`、`ifeval_150.jsonl`、`gsm8k_100.jsonl`、`bfcl_100_ids.json`、`manifest.json`）。
- 生成结果（不入库）：本地 `.cache/new_expert_work/v33/external_small/`；远端 `/root/autodl-tmp/eval/external_small/`。四个 `*_external_summary.json` 含逐科/逐类 by_type 与预测分布；`*_cmmlu_scored.jsonl`、`*_ifeval_scored.jsonl` 为逐题明细。**已跑完，不要重跑**，除非换模型或换集。
- 运行 `_external_small_pilot.sh` 的上游日志在远端 `/root/_dl/external_small.log`；v28_replace 的 Panel A+B 日志在 `/root/_dl/v28replace_external.log`。
- 复现（002）：
  ```bash
  cd /root/repo && EVAL_DTYPE=bf16 /root/miniconda3/bin/python -u ops/eval/_external_small_run.py \
    --ckpt <ckpt.pt> --name <name> --out-dir /root/autodl-tmp/eval/external_small
  ```
  本地评分（Windows 需 `PYTHONUTF8=1`）：
  ```bash
  PYTHONUTF8=1 python ops/eval/_score_external_small.py --run-dir .cache/new_expert_work/v33/external_small --name <name>
  ```
