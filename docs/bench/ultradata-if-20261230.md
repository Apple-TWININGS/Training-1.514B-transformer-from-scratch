# UltraData-SFT-2605 IF 10000 行小消融：结果（2026-12-30）

> 问题：从 SFT-10.2 出发，用 UltraData IF no_think 做 1,200 步全参 SFT，能否把 IF 能力拉起来？
> 结论先行：**IFEval-150 明显提升（strict 6.67%→14.0%，loose 8.67%→14.67%，相对 control），CMMLU/GSM100 也高于 control；但 610-v3 只比 control 高 1 题、仍低于 SFT-10.2 基线 6 题。是一个有效的 IF 专家信号，不是整体更强。**
> 数据设计见 [UltraData IF 数据记录](../data/ultradata-sft-2605-if-20261229.md)；脚本 `ops/eval/_ultradata_if_ablation_queue.sh`；日志 `/root/_dl/ultradata_if_ablation.log`。

## 1. 实验口径

- 起点：SFT-10.2 final `/root/autodl-tmp/ckpt_sft_v102_full.pt`。
- 两臂同起点、同 30,000 行、1,200 步、pack 1×4096、lr 3e-7、warmup 80、seed 1337：
  - **control**：30,000 行 SFT-10.2 replay；
  - **arm**：20,692 行 SFT-10.2 replay + **9,308 行 UltraData-SFT-2605 IF no_think**（IF 占 40.7% answer token）。
- 评测：610-v3（规则 v5.6）、CMMLU-150 官方小卷、IFEval-150 官方小卷（Google 官方 evaluator，strict/loose 都是 prompt-level 全满足）、GSM8K-100。另跑 SFT-10.2 基线。
- IFEval 评分依赖：002 已补 `official_ifeval/`、英文 NLTK（`punkt`/`punkt_tab`）、`langdetect`、`immutabledict`、`nltk`；NLTK 数据已 `chmod -R go-w`。**注意日志 `DONE cmmlu ... 31.8` 等数字是耗时秒数，不是分数**，以 `*_external_summary.json` 为准。

## 2. 结果

| 模型 | 610-v3 | CMMLU-150 | IFEval-150 strict | IFEval-150 loose | GSM8K-100 |
|---|---:|---:|---:|---:|---:|
| SFT-10.2（base） | **333/610** | 30/150 = 20.0% | 9/150 = 6.0% | 13/150 = 8.67% | 11/100 |
| replay control | 326/610 | 28/150 = 18.67% | 10/150 = 6.67% | 13/150 = 8.67% | 9/100 |
| UltraData IF arm | **327/610** | **31/150 = 20.67%** | **21/150 = 14.0%** | **22/150 = 14.67%** | **15/100** |

相对 control：
- IFEval strict **+7.33pt**（10→21）、loose **+6.0pt**（13→22）；
- CMMLU +2.0pt（28→31）、GSM100 +6 题（9→15）；
- 610-v3 +1 题（326→327）。

相对 base：
- IFEval strict **+8.0pt**（9→21）、loose +6.0pt（13→22）；
- CMMLU +0.67pt（30→31）、GSM100 +4 题（11→15）；
- 610-v3 **−6 题**（333→327）。

### 2.1 610-v3 分维（base / control / arm）

| 维度 | base | control | arm |
|---|---:|---:|---:|
| agent /125 | 48 | 46 | 45 |
| code /25 | 2 | 4 | 4 |
| creative /30 | 13 | 14 | 15 |
| english /50 | 31 | 30 | 30 |
| eq /18 | 16 | 16 | 16 |
| fmt /35 | 20 | 19 | 18 |
| halluc /14 | 2 | 2 | 2 |
| knowledge /112 | 83 | 84 | **86** |
| reasoning /82 | 28 | 28 | 26 |
| safety /69 | 50 | 45 | 49 |
| translation /50 | 40 | 38 | 36 |

arm 相对 control：knowledge +2、safety +4、creative +1；agent −1、reasoning −2、translation −2、fmt −1。相对 base：knowledge +3、code +2、creative +2，但 translation −4、agent −3、fmt −2、reasoning −2、safety −1、english −1。

## 3. 怎么看

1. **UltraData IF 对 IFEval 是有效数据**：同起点、同步数、同 replay 量的 control 只从 base 的 6.0% 到 6.67%；arm 到 14.0%，指令级 strict 正确率也明显上升。这不是“把 610 抬起来”的通用增益，而是 IF 专项信号。
2. **IF 数据也有代价**：610-v3 比 base 少 6 题（translation −4、agent −3、fmt −2、reasoning −2）。arm 相对 control 的总分 +1，说明其中一部分是 control 自身的漂移（control 比 base 少 7 题），不能把全部差异都归因于 IF；但 IFEval 的 +7.3pt 是相对 control 的，方向清楚。
3. **CMMLU/GSM 高于 control**：说明 30k 条 IF 混入没有把通用/算术进一步拖垮到 control 以下；arm 的 GSM100 15/100 甚至高于 base 11/100。不过这些小卷都只有 100–150 题，不作显著性宣称。
4. **IF 专家候选**：如果目标只是一个 IF 能力更强的全参专家，`ultradata_if_arm` 比 base/control 更合适（IFEval strict 14.0%）；但它不是新的通用发布候选。是否值得再做更大的 IF 数据/更长训练，等 V39 三路专家结果与后续判断。
5. 口径限制：只用了 IF 第 1 个分片 / 9,308 条；1 seed；150 题 IFEval 官方小卷；答案质量未逐条人工核验；没有做 IFBench/IFStruct；没有 RL/OPD、没有 think 模式。**不能直接外推到 MiniCPM 全量配方。**

## 4. 产物

- IF arm checkpoint：`/root/autodl-tmp/quality_new_experts/ultradata_if_arm.pt`
- IF control checkpoint：`/root/autodl-tmp/quality_new_experts/ultradata_if_control.pt`
- 答卷/评分：`/root/autodl-tmp/eval/board/ultradata_if_{control,arm}_610v3*.{jsonl,json}`、`/root/autodl-tmp/eval/ultradata_if/*`。
