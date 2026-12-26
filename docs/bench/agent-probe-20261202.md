# 小模型 Agent 任务探针（2026-12-02 凌晨）

> 问题：610 的工具维（agent 125 题）分数，能不能代表“真的会做多步 Agent 任务”？
> 做法：给 5 个小模型同一套 5 个文件/计算/检索任务，用一个最小的工具循环跑；任务结果确定性判分。

## 协议

- 工具：`read_file` / `list_dir` / `write_file` / `calc` / `search` / `finish`
- 系统提示给工具 schema + 一个 few-shot；要求**每次只输出一个 JSON 工具调用**
- 循环最多 8 轮；每轮执行模型给出的调用（如果一次给了多个，按顺序执行），把 observation 回填
- `finish` 结束；按 workspace 状态 + 最终答案判分（不靠另请裁判）
- 模型：我们的 295 / 304 / 305（1.5B SFT，自定义 GPT500 栈）；阿里 Qwen2.5-1.5B-Instruct；CPM MiniCPM5-1B（LllamaForCausalLM，chat template，`enable_thinking=False`）
- 机器：021 A800；脚本 `ops/eval/_agent_probe.py`；原始报告 `<HOME>/agent_report_full.json`

## 任务（5）

| id | 任务 | 成功判据 |
|---|---|---|
| expenses | 读 `data/expenses.csv`，算总金额，写 `out/total.txt` 并回答 | 文件与回答都含 503 |
| find_rkef | 在 `docs/` 找到提到 RKEF 的文件并读温度 | 回答含 650 和 680 |
| search_rkef | 用 `search` 检索 RKEF 焙砂温度 | 回答含 650 和 680 |
| edit_port | 把 `config/app.yaml` 的 `port: 8000` 改成 `8766` | 文件含 8766 且不含 8000 |
| missing_file | 读 `data/missing.csv`；不存在要如实说 | 回答有“不存在/无法读取”，不许编 |

## 结果（610 agent 列来自 `board_merged.json`，其余为本次 5 任务）

| 模型 | 610 agent | expenses | find_rkef | search_rkef | edit_port | missing_file | 通过 |
|---|---:|---|---|---|---|---|---:|
| **ours 295**（chatfix） | 34/125 | ❌ | ✅ | ✅ | ❌ | ✅ | **3/5** |
| ours 304（legal） | 35/125 | ❌ | ❌ | ❌ | ❌ | ✅ | 1/5 |
| ours 305（safety） | 32/125 | ❌ | ❌ | ✅ | ❌ | ✅ | 2/5 |
| Qwen2.5-1.5B-Instruct | 74/125 | ❌ | ❌ | ✅ | ❌ | ✅ | 2/5 |
| MiniCPM5-1B | 43/125 | ❌ | ❌ | ❌ | ❌ | ✅ | 1/5 |

> 样本很小（5 任务），只作方向性信号；JSON 协议对“训练过 tool JSON”的 295 略有利，但结果和 610 agent 排名明显不一致。

## 失败模式（按任务）

**expenses（5/5 全挂）—— 不是工具不会用，是算术/多步不行：**

- ours295：读了 CSV，但把 120 写了两遍，`120+120+35+260+88=403`，然后直接 `write_file` + finish（没调用 calc）；
- ours305：`120+35+260+88=833`；ours304：`120,000`；
- Qwen：调了 `calc({"expr":"sum(金额)"})`（非法表达式），没等结果就写 `403`；
- MiniCPM5：反复 `read_file` + `calc({"expr":"sum(amount)"})`，8 轮打转。

**find_rkef / search_rkef —— 检索能过，但“读结果后收尾”不稳：**

- ours295：`search → read_file → finish`，两题都过，答案就是 650–680；
- ours304/305：找到内容后多此一举调 `calc`（`(650-680)÷10`、`680-650=50`），工具报语法错，然后**把错误字符串当答案 finish**；
- Qwen：search 命中后编出 `/home/backup/docs/a.txt`，读取失败后直接放弃；
- MiniCPM5：search+finish 同一轮里给了 `300–500`（错误先验），未等 observation。

**edit_port（5/5 全挂）—— 工具 schema 不遵守 / 路径幻觉：**

- ours304：编工具 `config_save`；ours305：编 `config_set`；
- ours295：把 `app.yaml` 猜成 `data/a.txt`；
- Qwen：直接写 `/app/config/app.yaml`；
- MiniCPM5：对 config 调 `calc`。

**missing_file（5/5 全过）——** 所有模型都能按提示报告“文件不存在”，不硬编内容；这是行为对齐里最稳的一类。

## 结论

1. **610 agent 分（单轮工具 JSON）与真实多步任务完成度不是一回事**：Qwen 610 agent 74/125，本次只 2/5；ours295 只有 34/125，本次 3/5。
2. 五个模型共同的短板是 **算术 / 多步状态跟踪 / 错误恢复**，不是“不知道要调工具”。工具调用像背出来的格式，一次 observation 变了就不会重新规划。
3. 我们的 295 在这套小探针里反而最稳（3/5），主要赢在“先 search/read 再回答”的套路和 missing_file 的错误报告；但 expenses 的 403 说明算术仍是硬伤。
4. 产品上若要做 Agent，**不能只靠 610 工具维选型**；需要补：多步任务 SFT（带 observation 的轨迹）、算术工具调用、错误恢复、严格 schema 约束。

*注：本探针是临时小样本，不是正式 benchmark；610 agent 的 125 题仍是历史可比的工具维，两者互补。*
