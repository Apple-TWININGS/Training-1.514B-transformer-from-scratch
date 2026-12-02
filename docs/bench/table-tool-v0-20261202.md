# Table-tool SFT 结果（HardBench v1，2026-12-02）

## 训练

- 起点：`toolv0`（HardBench v0 table-tool 10/10 的臂）
- 数据：2,200 条 table tool 调用（`{"tool":"table","args":{"op":"sum/max/min/avg/count","values":[...]}}`）
  - 4 种表头/格式：项目-金额、A-B、商品-金额、部门-预算
  - 200 条错误恢复（values 混入非数字 / op 非法）
  - 不含任何“直接答表”样本
- 混合：2,200 + 8k chatfix + 1k safety；700 步，lr 5e-7，从 `sft_tool-v0` 起
- 输出：`sft_tabletool-v0-b100.pt`

## 结果（HardBench v1，90 题）

| 臂 | table 直接答 | table 工具执行 | 工具执行成功率 | 610 语义 / 500 语义 | 610 规则 |
|---|---:|---:|---:|---:|---:|
| toolv0（起点，未补训） | 0/20 | **14/20** | 20/20 | **285 / 247** | — |
| **tabletool-v0（本臂）** | 1/20 | **14/20** | 20/20 | **284 / 244** | 262/610 |
| ours 295 | 1/20 | — | — | 289 / 246 | — |
| ours V10 | 0/20 | — | — | 281 / 242 | — |

- **直接答表仍然无效**：1/20，和 295/V10 的 0–1/20 一样。
- **工具执行没有提升**：从 toolv0 的 14/20 到 14/20，execution 都是 20/20。
- **610 还略降**：284/244 vs 285/247，说明这批数据对通用能力没有正贡献。

## 为什么没提升

v1 的 20 道 table 里，后 10 道不是简单 `sum(values)`：

- 数量×单价（`table-15`）
- 原价×折扣（`table-16`）
- 只对 >100 的行求和（`table-14`）
- 两张表分别求和再相加（`table-20`）

通用 `table(op, values)` 只能算传入的 values；模型仍要自己完成**列选择、乘法、折扣、过滤、跨表合并**——这正是 1.5B 弱的地方。toolv0 在 v0 的 10 道简单表上 10/10，到了 v1 就卡在 14/20。

## 结论 / 下一步

1. **停止“直接答表”和“通用 table-tool”这两条 SFT 路线**；不继续堆 table 数据。
2. 产品侧走**结构化工具**：`table_sum(col)`、`table_weighted(col_qty,col_price)`、`table_filter_sum(col,op,value)`、`table_join_sum(...)`，或直接 pandas/Python 执行；模型只负责选 op 和填参数。
3. 评测继续拆两栏：**table-direct（能力）** 和 **table-tool（产品路径）**，不混进总分误导。
4. 这个臂不进入主线；保留 `sft_tabletool-v0` 作为负结果记录。

数据：`.cache/tabletool_sft_v0.jsonl`（2,200 条）；构建脚本 `ops/sft/_build_tabletool_sft.py`；评测 `ops/eval/_hardbench_tool.py`（v1 `--data-dir docs/bench/hardbench_v1`）。
