# MoE 专家挑选与路由：离线可行性评估（2026-12-29）

## 0. 结论

- **A（权重合并）**：`v38_soup_v28_replace` = **610-v3 规则 351 / 610**（general140_v25 85/140），仍是当前最好的单体点估计。本轮没有找到超过它的新 soup。
- **B（全参专家切换）**：离线**空间存在**——逐维 oracle **371**（+20 over 351），逐题 oracle **449**（+98）；但**当前可实现的路由器没有稳定净收益**：
  - 规则路由器：**342**；
  - TF-IDF + 逻辑回归任务维度分类器（5 折 CV 维度准确率 **95.6%**）路由：**346**；
  - 加置信度回退、τ 事后挑 0.6 时达到 **357**，但这是乐观值；
  - 嵌套 CV（每折内部选 τ，5 个随机种子）得到 **354 / 360 / 344 / 341 / 360，均值 351.8**，与单模型 351 基本持平，τ 在折间从 0.3 漂到 0.8。
- **结论：MoE/多专家切换有实验成果（原型、离线路由、oracle 上界），但当前没有明显优于 SFT-Soup。** 这条线保留为研究（MoE 权重是研究产物，不预设部署目标），单模型 SFT-Soup 作为当前参照；路由精度再高，只要 per-dim 增益小、误路由有代价，就还没有形成明确的净收益。
- 以上全部是 610-v3 **规则 v5** 口径的离线模拟；**没跑语义判、没做显著性检验、只有一个评测集**。负结果保留。

## 1. 候选池与单体成绩（610-v3，规则 v5）

| 臂 | 610-v3 | general140_v25 | 备注 |
|---|---:|---:|---|
| base SFT-10.2 | 333 | 83 | 基线 |
| V31 knowledge | 325 | 82 | 知识 slice 强 |
| V31 fmt | 330 | 80 | 格式/等值 slice 强 |
| V32 Agent+Code | 337 | 82 | code/reasoning slice 强 |
| V33-DPO | 320 | 85 | |
| V33-DPO2 | 322 | 84 | translation/halluc slice 强 |
| V28 English | 322 | 87 | english slice 强 |
| V34 English patch | 309 | 81 | safety slice 强 |
| V37 soup_all | 350 | 85 | |
| V37 ties5 | 337 | 90 | v25 最高，但总分低于 soup_all |
| **V38 soup_v28_replace** | **351** | **85** | 当前最好单体 |
| V38 soup_v32_20_v28 | 350 | 84 | 官方；路由池未纳入（本地答卷文件为 patch 前版本 348） |

## 2. 逐维 oracle（8 专家 + 3 soup）

| dim | 选中臂 | 该维得分 |
|---|---|---:|
| agent | base | 48 / 125 |
| code | V32 Agent+Code | 9 / 25 |
| creative | V37 soup_all | 17 / 30 |
| english | V31 knowledge | 32 / 50 |
| eq | V31 fmt | 18 / 18 |
| fmt | V31 fmt | 22 / 35 |
| halluc | V33-DPO2 | 4 / 14 |
| knowledge | V31 knowledge | 91 / 112 |
| reasoning | V32 Agent+Code | 32 / 82 |
| safety | V34 English patch | 57 / 69 |
| translation | V33-DPO2 | 41 / 50 |
| **逐维 oracle** | | **371** |

- 最省事的观察：**多数维度上，base 或 soup 已接近该维最优**；knowledge 和 knowledge/fmt 有清晰专家优势；但 agent 用 base、safety 用 V34、translation 用 DPO2 等只在少量题上拉开差距。
- **逐题 oracle = 449**：每题只要池里有一个臂答对就算对；这个数很大，但需要“知道每题哪个臂答对”的不可用信息，只是空间上界。
- 8 个专家单独（不含 soup）时：逐维 oracle 369、逐题 442、CV 路由 346。

## 3. 路由器

### 3.1 规则路由器（342）

按可读规则分流：工具调用类 → V32 Agent+Code，翻译 → V33-DPO2，print/格式 → V31 fmt，英文 → base，其余 → soup_v28_replace。分流数量：

- soup_v28_replace 382、V31 fmt 114、base 62、V33-DPO2 33、V32 19。

结果 **342**，比 soup_v28_replace 低 9。硬规则把太多“本应由 soup 处理”的题分给了专家。

### 3.2 TF-IDF + 逻辑回归任务路由器（CV 346）

- 输入：610 题的题面文本；特征：`char_wb` 2–4 gram，30000 维，`min_df=2`；
- 分类器：`LogisticRegression(C=1, class_weight="balanced")`，预测 11 个维度标签；
- 5 折 CV（每折在训练折上重新选“每个维度用哪个臂”）：
  - 维度准确率 **95.6%**；
  - 路由分数 **346**（折：72 / 69 / 68 / 68 / 69）；
  - 仍低于 soup_v28_replace 351。
- 说明：题面模板化程度高，维度分类看似很容易；但 610 题里~27 道误分会抵消 per-dim 的 +20 空间，而每维选中的臂相对 soup 的优势原本就只有几题。

### 3.3 加置信度回退（事后 357，嵌套后 351.8）

- 思路：分类器最高概率 < τ 时回退到 soup_v28_replace，避免误路由；
- 在同一 CV 上看不同 τ：0.3→348、0.4→348、0.5→356、**0.6→357**、0.7→351、0.8→352、0.9→351、0.95→351、1.0→351；
- **357 是事后挑 τ 的乐观值**。改成嵌套 CV（每折内部 5 折选 τ，外层测试不动）后：
  - 5 个随机种子总分：**354 / 360 / 344 / 341 / 360**，均值 **351.8**；
  - 各折选出的 τ 分布在 0.3–0.8，不稳定；
  - 与单模型 351 的差异在随机波动范围内，**不构成稳定改进**。

### 3.4 general140_v25 切片

- base 83、soup_all 85、ties5 90、soup_v28_replace 85（v25 110 题里）；
- v25 逐维 oracle 98、逐题 oracle 114、规则路由 90；
- 结论一致：小切片上的路由提升同样没有稳定超过单模型。

## 4. 解读与限制

- **oracle 是上界，不是可部署成绩**：逐维 oracle 假设知道每道题的确切维度；真实流量需要在没有 eval 标签的情况下预测路由，而且真实 prompt 比 610 更杂。
- **维度分类 95.6% 已经很高，但不够**：路由收益 = 正确路由的增益 − 误路由的损失；per-dim 领先幅度小，误路由代价就吃掉了大部分收益。
- **服务成本**：8 个全参专家意味着同时持有/切换 8 份 1.5B 权重（每份约 3 GB bf16）；单模型 soup 只有一份。当前 +0~6 题的潜在收益完全不值得这个成本。
- **未做**：语义判（strict / hybrid）；显著性检验；真实在线流量路由；跨评测集验证。
- **会改变结论的情形**：出现每个 slice 都比 soup 高 ≥10 题的专家；或路由器能在**留出集**上稳定拿到 >351 且误路由成本可控；或需要“按任务硬约束”切换不同模型（如工具调用只能用某专家）。在这些出现前，MoE 切换作为研究方向保留，不作为发布路线。

## 5. 复现

```bash
python ops/eval/_routing_v3.py
```

- 脚本：`ops/eval/_routing_v3.py`（仅本地 CPU，无 GPU / 无 API）。
- 输入：`docs/bench/general140_v25.jsonl`、远端/本地的 610-v2 逐题答卷、new65、patch5、`v38_soup_v28_replace_610v3`；评分复用 `dist/judge_v5` 与 `_board610_score.py` 的 v3 装载。
- 口径：**610-v3 规则 v5**；`v38_soup_v32_20_v28` 因本地答卷为 patch 前版本（348）未纳入路由池。
- 同页所有数字为单个评测集上的点估计；不声称统计显著。

（2026-12-29；内部离线分析；MoE 路由负结果 / 中性结果。）

## 6. 追加：per-question 路由器 pilot（2026-12-29 晚）

前面的 TF-IDF 路由器只预测 11 个“维度”，再按维度选专家（CV 346 / 嵌套 351.8）。这节试一个更直接的
“逐题专家正确率”路由器：

- 每个专家（8 个 full-parameter 专家 + soup）训练一个 TF-IDF char 2–4 gram + LogisticRegression
  的“这题我会不会答对”二分类器；
- 测试时取预测正确率最高的专家；只有它比 **soup 的预测正确率**高出 margin 才切换，否则回退 soup；
- 无 API、只在 CPU 上跑；标签仍是 **610-v3 规则 v5**；脚本 `ops/eval/_routing_v3_smart.py`。

结果：

| 路由器 | 结果 | 说明 |
|---|---:|---|
| soup_v28_replace 单体 | **351** | 基线 |
| 维度 router（旧） | 346 / 嵌套 351.8 | 维度 CV 95.6% |
| per-question router，5 折随机 CV（未嵌套 threshold） | 361 / 364（两 seed） | 阈值事后看，偏乐观 |
| per-question router，**嵌套 CV**（内层选 margin） | **358 / 359**（两 seed） | margin 折间在 0.03–0.20 漂 |
| 留出 65 道新题（new65） | **35 vs 33** | 仅 +2 |
| 按维度分组 CV（含 unseen 题型） | 最好 **351** | 无净增益 |
| 专家-only 逐题 oracle | 442 | 加上 soups 的 oracle 为 449 |

解读：

1. **逐题正确率预测比“维度分类”更对路**：嵌套 CV 约 +7/+8，说明 prompt 文本里确实有
   超出任务维度的信号（难度/题型/问法）；但 **同分布随机 CV 不能证明泛化**。
2. **新题 65 道仅 +2；按维度分组没有增益**：当前收益大概率来自与 610 题面同模板的分布；
   换题型/模板后 router 还没学会，阈值也不稳定。
3. 规则标签仍有已知噪声（关键词判），所以这里的 +7 不是“语义事实率 +7”；V31a 的答卷分析
   已经看到 router 可能在格式/翻译上赚、在 knowledge 上亏。
4. **专家本身的质量仍是上限**：BFCL-400 单独归因显示 V32 66.25%、V29 65.75%、
   V21 codetool 65.25%，都高于 soup 61.25%；soup 在稀释强专家。强专家 + 可靠 calibration
   才是 smart router 的前提；MLP-only 专家不行。

下一步建议（不在本轮自动执行）：

- 先收集 **1–2k 条独立 calibration prompts**（避开 610 题面/模板），用 8 个强专家 + soup 跑出
  逐题正确性标签；用 **按任务/来源分组** 的嵌套 CV 训练 per-question router；
- 特征加入 **任务/维度分类概率、soup 自置信度、问题长度/语言/难度、模型隐藏态或小 embedding**；
  有时加 **verifier/自一致性** 做 cascade，比纯 router 更可靠；
- 训练目标用“专家正确率 / 相对 soup 的 gain”，必须带 **回退到 soup/base** 的 abstention，
  margin 在外层测试上不调；只在**独立留出集**上报告；
- 先做 **sequence-level 模型路由**；token-level MoE gate 要等专家具备 attention 侧能力（S2）后再谈。

---

## 7. 2026-12-30 追加：新 6 臂 oracle、六专家融合失败与 V31b 状态

### 7.1 新 6 臂（610-v3en）oracle 上界

用 base、SFT-Soup、V41 math、V41 tool、UltraData IF arm、V42 SFT 六个臂的 610-v3en 逐题答卷（同一判据）重做 oracle：

- per-question oracle **432/610**（SFT-Soup 354，+78）；静态“每科选最强单模型” **376**（+22）。
- soup + 专家 oracle：`+V41 tool` 383、`+IF arm` 400、`+V42` 421、`+V41 math` 430、全 6 臂 432。
- 单臂对 soup 的“救回 / 丢掉”：V42 41/50、V41 math 30/49、V41 tool 29/39、IF arm 29/52、base 33/53。互补性真实存在，但没有任何单臂能替代 soup。
- 仍是**不可实现的上界**；本轮没有在 v3en 上重跑维度/逐题 router，所以不能把 432 当作路由收益。

### 7.2 三个六专家权重融合都失败

- IF6（base .40 + 6×.10，含 IF arm）：610 343、CMMLU 16.67%、IFEval strict 10.0%、BFCL 61.25%、GSM100 17。
- V42six（V42 替 IF）：610 348、GSM100 18；全 610 语感最高 3.577，但整体事实错误 34.7%、知识 40.0%。
- Toolsix（V41 tool 替 IF）：610 344、BFCL 61.75%、strict 语义 254（≈soup 253）、hist 278；事实错误 34.9%、知识 38.2%。
- 三个都没有超过 SFT-Soup（610 354、hist 284、整体事实错误 21.9%）。**权重融合不是“把专家加进去就变强”；MoE 路由的 oracle 空间也没有被这些 soup 实现。**

### 7.3 语义 / 事实补充

- 10 臂语义/语感/事实报告：[semantic-language-fact-610v3en-20261230.md](semantic-language-fact-610v3en-20261230.md)。
- 纯文字语感 base 最高（3.59）；全 610 语感 V42six/Toolsix 最高（3.58/3.56），但两者事实错误率也最高（34.7/34.9%）；SFT-Soup 整体事实错误最低 21.9%，但知识题 37.6%（IF arm 30.0%、V41 tool 32.1% 更低）。
- 含义：router 的目标不能只是 610 规则分；需要把**语义严格正确、事实错误率**作为约束，否则可能路由到“更顺但更会编”的专家。

### 7.4 V31b aux-free bias 与当前结论

- MLP-only 线：V30 6 专家 top-2 308、V31a anchor+top-1 325，均低于 anchor 330；V31a 答卷 69.2% 改写但净 −5，问题在 MLP 残余增益太小/误伤 knowledge，不在负载均衡。**MLP-only MoE 已停止。**
- V31b（selection-only bias，`gamma=0.002`，6000 步，610-v2 vs V31a/anchor）已实现并排队，等 V41 mt_en_clean 结束后启动；它是 MLP-only 路线的最后一个 bias 变量检查，不预期改变“MLP-only 不行”的结论。
- **当前判断：MoE 线有真实实验成果，但没有明显优于 SFT-Soup。** 全参专家路由有较大 oracle 空间（v3en 432 vs 354），但 12-29 的维度/逐题 router 在独立新题上只有 +2（35 vs 33），嵌套 CV 的 +7/+8 未在留出集复现。我们把这些 MoE/MoE-switching 权重当作研究产物，而不是部署目标；SFT-Soup 仍是单模型参照。
- 若继续 MoE 研究，下一步是：在新 6 臂 + 独立 calibration prompts 上重跑 per-question router（占位/事实约束、回退 soup），以“独立留出集 + 事实错误率”为硬门槛；或者先做任务级静态路由（工具/翻译/数学）看目标专项是否稳定高于 soup。没有独立留出收益前，MoE 只保留为研究，不作为优于 SFT-Soup 的模型。
