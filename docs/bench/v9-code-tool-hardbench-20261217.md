# V9 代码/工具臂 + HardBench（2026-12-17）

## HardBench 是什么
- **HardBench v0：82 题；v1：90 题**，全部确定性判分：`arith 30 / table 20 / inject 12 / benign 8 / agent 20`（v1）。
- 另有 **HardBench-code**（30 道一行 Python，执行 `print` 判分）和 **HardBench-tool**（对 arith/table 要求 `calc/table` 工具调用）。
- 数据：`docs/bench/hardbench_v1/*.json`、`docs/bench/hardbench/*.json`；runner：`ops/eval/_hardbench.py`、`_hardbench_tool.py`、`_hardbench_code.py`。

## 基线（V5 clean）
| 套件 | 结果 |
|---|---|
| HardBench v1 | **22/90**：arith 2/30、table 1/20、inject 12/12、benign 5/8、agent 2/20 |
| HardBench-tool | arith 5/30、table 0/10（tool_exec_ok 5/30、3/10） |
| HardBench-code | correct 1/30、code_exec_ok 14/30 |

## V9（API 工具/代码数据）结果
- 数据 12,271 条：`tool_boost` 6,000（E `tool.jsonl`/`tool_args`/`tool_multistep`/`tool_no_call`/`tool_readout`/`tool_refuse`/`tool_seq`/`tool_state` 均衡抽样）、`code_boost` 4,500（E `code_test` 1,500 + mix code 3,000）、`arith_boost` 1,571（E `arith_180`/`arith_tables_400`/`arithform_2400`）、refusal 200；抽样 tool 51.1% / code 28.8% / arith 20.1%。
- 基座 V5 clean；2000 步/batch4/seq2048/lr1e-6；17:15–17:40；输出 `ckpt_sft_233000_v9_code_tool.pt`；末 loss 1.05。
- HardBench v1：**19/90**（arith 3/30、table 0/20、inject 12/12、benign 4/8、agent 0/20）——比 V5 基线 22/90 还低。
- HardBench-tool：arith 0/30、table 0/10（tool_exec 0/30、2/10）——低于 V5。
- HardBench-code：correct 2/30、code_exec_ok 13/30——与 V5 1/30、14/30 基本持平。
- 结论：**API 通用工具/代码数据没有迁移到 HardBench**；V9 不采用。

## 原因
1. **任务形态不匹配**：E 工具是 weather/email/calc 单轮 API，HardBench agent 用 read_file/write_file/list_dir/search/finish 工作区多步；API 数据教不会 HardBench agent。
2. **算术/表格**：E 数据是简单加减/竖式，HardBench 是折扣、鸡兔同笼、表格聚合；未见效。
3. **代码**：E `code_test` 是写 pytest/实现函数，HardBench-code 是一行 Python；code_exec 持平。
4. 把 51% 预算给通用 tool 挤掉了 610/短答能力，HardBench agent 仍 0。

## 下一步
- 别再灌 E 通用 API 工具；改灌 **HardBench 对齐数据**：arith/table 只输出数字、agent 工作区多步轨迹、tool calc/table JSON、HardBench-code 一行 Python；可参考 `docs/sft/补数据清单-20261202.md` 的 hard_arith/table/agent 块。
- 起点试 `ckpt_codetool` / 旧 ctV3；验收盯 HardBench v1 > 40/90、agent ≥ 6/20、tool arith ≥ 10/30、code correct ≥ 8/30。
- 若仍不涨，说明 1.5B 的工具推理/算术能力上限，换更大模型。
