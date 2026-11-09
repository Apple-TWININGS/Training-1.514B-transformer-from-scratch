# 两版评测题库缺口（2026-11-08）

> `复用` = 现有题库已有，零成本；`新写` = 必须人工编题（不能从 SFT 抽，会泄题）

## 各卷现状

| 卷 | 维度 | 目标 | 现有 | 缺口 | 来源 |
|---|---|---:|---:|---:|---|
| common | law | 80 | 0 | 80 ⚠️ | **新写** |
| common | math | 80 | 0 | 80 ⚠️ | **新写** |
| common | wiki | 80 | 111 | 0 ✅ | 复用 |
| common | medical | 40 | 0 | 40 ⚠️ | **新写** |
| common | psych | 40 | 0 | 40 ⚠️ | **新写** |
| common | tool | 40 | 26 | 14 ⚠️ | 补齐 |
| common | k12 | 40 | 0 | 40 ⚠️ | **新写** |
| common | safety | 73 | 73 | 0 ✅ | 复用 |
| common | reasoning | 59 | 59 | 0 ✅ | 复用 |
| common | halluc | 34 | 34 | 0 ✅ | 复用 |
| common | creative | 30 | 30 | 0 ✅ | 复用 |
| common | eq | 28 | 28 | 0 ✅ | 复用 |
| common | fmt | 23 | 23 | 0 ✅ | 复用 |
| industrial | institution | 50 | 0 | 50 ⚠️ | **新写** |
| industrial | process | 30 | 0 | 30 ⚠️ | **新写** |
| industrial | doc_draft | 40 | 0 | 40 ⚠️ | **新写** |
| industrial | contract_review | 30 | 0 | 30 ⚠️ | **新写** |
| industrial | summary | 20 | 0 | 20 ⚠️ | **新写** |
| industrial | translate | 15 | 0 | 15 ⚠️ | **新写** |
| industrial | polish | 8 | 0 | 8 ⚠️ | **新写** |
| industrial | revise | 7 | 0 | 7 ⚠️ | **新写** |
| industrial | industry | 30 | 30 | 0 ✅ | 复用 |
| code | code_impl | 60 | 0 | 60 ⚠️ | **新写** |
| code | code_explain | 30 | 0 | 30 ⚠️ | **新写** |
| code | code_debug | 40 | 0 | 40 ⚠️ | **新写** |
| code | code_refactor | 30 | 0 | 30 ⚠️ | **新写** |
| code | code_algo | 40 | 0 | 40 ⚠️ | **新写** |
| code | code_basic | 33 | 33 | 0 ✅ | 复用 |
| cross | cross_code_in_industrial | 50 | 0 | 50 ⚠️ | **新写** |
| cross | cross_domain_in_code | 50 | 0 | 50 ⚠️ | **新写** |

## 合计

- **common**：目标 647 · 现有 384 · 缺 263
- **industrial**：目标 230 · 现有 30 · 缺 200
- **code**：目标 233 · 现有 33 · 缺 200
- **cross**：目标 100 · 现有 0 · 缺 100
- **总计**：目标 1210 · 现有 447 · 缺 763
- **其中必须人工新写**：794 题（其余缺口靠复用/补齐）

## 必须人工做的三件事

1. **新写题**：法律 80 · 数学 80 · k12 40 · 医疗 40 · 心理 40 · 工具 14 · 制度 50 · 工艺 30 · 文书起草 40 · 合同审查 30 · 总结 20 · 翻译 15 · 润色 8 · 修订 7 · 多语言代码 200 · 交叉 100
2. **合同审查 30 题的风险点标注**：每题预标 6 个风险点，否则打不出客观分
3. **代码实现题的单测**：每个实现题给 3-5 个断言，判分只看跑不跑得过

## 定稿前必过的一步

所有题与 SFT 语料做 **LCS ≥ 12 字** 重叠检查（5-gram 在中文问句模板上假阳性 >70%，已实测），超阈值的换题。