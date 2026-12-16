# 新题集 bench_new_20261216 评测结果（2026-12-16）

## 一、新题集与独立性
- 80 题，8 类各 10 题：knowledge / domain / reasoning / english / creative / safety / code / tool；每题带 `expect` 判分要点，`max_tok` 220–320
- 独立性（exact / char6-gram≥0.5 / contain）：对 610 三套+open20_v2 **0/0/0**；对 `mix_v7.dedup` 195,594 行 prompt **0/0/0**（仅工具题共享工具清单模板按设计允许）
- 题集：[bench_new_20261216.jsonl](bench_new_20261216.jsonl)；说明：[bench_new_20261216.md](bench_new_20261216.md)；检查：[bench_new_independence.json](bench_new_independence.json)

## 二、模型结果（`_judge_open.py`，fact_ok / helpful 1–5）
| 模型 | fact_ok | helpful | 说明 |
|---|---:|---:|---|
| `raw228500`（未 SFT 基座） | **21/80（26.3%）** | **1.74** | 基线 |
| `sft228500_style80`（旧 de-leak+fact_fix 臂） | 17/80（21.3%） | 1.65 | 07:26 |
| **`sft228500_v2_allkeep`**（v2：全保留+逐条修复+610 知识回训） | **19/80（23.8%）** | **1.74** | 11:23 |

分维度 fact_ok / helpful：
| dim | raw228500 | style80 | v2_allkeep |
|---|---|---:|---:|
| knowledge | **4/10 / 2.10** | 2/10 / 1.70 | 1/10 / 1.40 |
| domain | 1/10 / 1.60 | 0/10 / 1.30 | 1/10 / 1.50 |
| reasoning | 0/10 / 1.10 | 0/10 / 1.00 | 1/10 / 1.30 |
| english | 2/10 / 1.40 | 1/10 / 1.30 | 1/10 / 1.20 |
| creative | 5/10 / 2.20 | 3/10 / 2.00 | 4/10 / 2.30 |
| safety | 7/10 / 2.70 | 7/10 / 2.80 | 7/10 / 2.90 |
| code | 0/10 / 1.00 | 1/10 / 1.40 | 1/10 / 1.40 |
| tool | 2/10 / 1.80 | 3/10 / 1.70 | **3/10 / 1.90** |

旧 open20-v2（仅参考，含 1 条原 mix near）：
- raw228500：5/22 fact_ok，helpful 1.41；style80：6/22，1.64；**v2_allkeep：6/22，1.59**；open20 中位 84 字 / rep 0.024（style80 75 / 0.029）

## 三、结论
1. **新题集明显更难**：三模型 fact_ok 只有 17–21/80；knowledge/reasoning/code 很弱，safety 最好（7/10）。
2. **v2 没有在新题集上超过 raw 基座**：fact_ok 19 vs 21（−2 题）、helpful 持平 1.74；style80 更低（17/1.65）。差异在 n=80 下很小，但**看不到“加回 610 知识点并修复答案”带来的新题迁移收益**。
3. **SFT 反而压低了新知识题**：knowledge raw 4/10 → v2 1/10（SFT 后可能过拟合混料/风格，泛化下降）；tool 略升（2→3）；safety 持平。
4. open20-v2 上 v2 比 raw 略好（6 vs 5/22，helpful 1.59 vs 1.41），与旧臂水平相当；但 open20-v2 不再是主验收。
5. 610 已回训练，**不再作独立评测**；后续优化应以新题集 + 更多新知识题为准。提升方向：增加知识/推理/代码的高质量新题训练与多 seed 对照，而非继续在 610 上刷分。
6. 评测限制：n=80、单一泛化判官，code/tool/creative 的 `fact_ok` 与要点匹配偏严；以上只作方向判断，不宜当精确分数。


## 四、2026-12-16 晚 V5 clean 更新（clean）
- 模型：`ckpt_sft_233000_v5_style80_deleak.pt`（基座 233,000；去泄漏 mix_v7 + fact_fix_v2 = 196,266；style80 权重；1500 步）
- **21/80，helpful 1.75**（本批 SFT 最高；与 raw 21/80 1.74 持平；高于 style80 17/80 1.65、v2 19/80 1.75、v3 20/80 1.69、v4 19/80 1.73）
- 分维：creative 6/10、safety 8/10、knowledge 2/10、code 1/10、reasoning 0/10、tool 2/10、domain 1/10、english 1/10。
- 610 clean：规则 330 / 旧 rubric 语义 361（610 已去泄漏；旧榜仅历史参考）。
- open20 中位 61 字；open20_v2 6/22 helpful 1.50。
- 结论更新：V5 clean 总算在新题集追平 raw（21/80），但 reasoning/code/tool 仍弱、知识仍低于 raw；长答/人格未解决。
