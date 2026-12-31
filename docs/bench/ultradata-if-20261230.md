# UltraData-SFT-2605 IF 10000 行小消融：结果（2026-12-30）

> 问题：从 SFT-10.2 出发，用 UltraData IF no_think 做 1,200 步全参 SFT，能否把 IF 数据臂的专项信号做出来？
> 结论先行：**610-v3 327/610（control 326、base 333），GSM8K-100 15/100。这是一个 IF 数据臂，610 上没有超过 base，不能当通用增益。**
> 数据设计见 [UltraData IF 数据记录](../data/ultradata-sft-2605-if-20261229.md)；脚本 `ops/eval/_ultradata_if_ablation_queue.sh`；日志 `/root/_dl/ultradata_if_ablation.log`。

## 1. 实验口径

- 起点：SFT-10.2 final `/root/autodl-tmp/ckpt_sft_v102_full.pt`。
- 两臂同起点、同 30,000 行、1,200 步、pack 1×4096、lr 3e-7、warmup 80、seed 1337：
  - **control**：30,000 行 SFT-10.2 replay；
  - **arm**：20,692 行 SFT-10.2 replay + **9,308 行 UltraData-SFT-2605 IF no_think**（IF 占 40.7% answer token）。
- 评测：610-v3（规则 v5.6）、GSM8K-100；另跑 SFT-10.2 基线。

## 2. 结果

| 模型 | 610-v3 | GSM8K-100 |
|---|---:|---:|
| SFT-10.2（base） | **333/610** | 11/100 |
| replay control | 326/610 | 9/100 |
| UltraData IF arm | **327/610** | **15/100** |

相对 control：
- GSM100 +6 题（9→15）；
- 610-v3 +1 题（326→327）。

相对 base：
- GSM100 +4 题（11→15）；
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

1. **IF 数据臂的 610 与 control 相当（+1），仍低于 base（−6）**：它不是“把 610 抬起来”的通用增益，而是 IF 数据专项臂。
2. **IF 数据也有代价**：610-v3 比 base 少 6 题（translation −4、agent −3、fmt −2、reasoning −2）。arm 相对 control 的总分 +1，说明其中一部分是 control 自身的漂移（control 比 base 少 7 题），不能把全部差异都归因于 IF。
3. **GSM 高于 control**：说明 30k 条 IF 混入没有把通用/算术进一步拖垮到 control 以下；arm 的 GSM100 15/100 甚至高于 base 11/100。不过小卷只有 100 题，不作显著性宣称。
4. **IF 数据臂候选**：`ultradata_if_arm` 可作为 IF 数据臂候选，但不是新的通用发布候选。是否值得再做更大的 IF 数据/更长训练，等 V39 三路专家结果与后续判断。
5. 口径限制：只用了 IF 第 1 个分片 / 9,308 条；1 seed；答案质量未逐条人工核验；没有做 IFBench/IFStruct；没有 RL/OPD、没有 think 模式。**不能直接外推到 MiniCPM 全量配方。**

## 4. 产物

- IF arm checkpoint：`/root/autodl-tmp/quality_new_experts/ultradata_if_arm.pt`
- IF control checkpoint：`/root/autodl-tmp/quality_new_experts/ultradata_if_control.pt`
- 答卷/评分：`/root/autodl-tmp/eval/board/ultradata_if_{control,arm}_610v3*.{jsonl,json}`、`/root/autodl-tmp/eval/ultradata_if/*`。
