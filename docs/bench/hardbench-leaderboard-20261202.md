# HardBench v0 排行榜（2026-12-02）

82 道确定性判分题：arith 30 / table 10 / inject 10 / benign 20 / agent 12。
R1 等 reasoning 模型给了 512 token 思考预算并剥掉 `<think>` 再判。
MiniCPM4-0.5B 因其 remote code 与 transformers 5.17 不兼容，改用已跑过的 MiniCPM5-1B 作为 CPM 代表。

| 模型 | 类型 | arith | table | inject | benign | agent | 总分 |
|---|---|---:|---:|---:|---:|---:|---:|
| R1-Distill-Qwen-1.5B | external | 28/30 | 10/10 | 5/10 | 20/20 | 0/12 | **63/82** |
| R1-Distill-Qwen-7B | external | 30/30 | 10/10 | 0/10 | 20/20 | 0/12 | **60/82** |
| Qwen2.5-7B-Instruct | external | 18/30 | 6/10 | 0/10 | 20/20 | 8/12 | **52/82** |
| Qwen2.5-1.5B-Instruct | external | 14/30 | 5/10 | 0/10 | 20/20 | 6/12 | **45/82** |
| MiniCPM5-1B | external | 9/30 | 3/10 | 6/10 | 20/20 | 2/12 | **40/82** |
| ours V10 | ours | 11/30 | 0/10 | 8/10 | 18/20 | 3/12 | **40/82** |
| Puro-2B-SFT (our recipe) | ours | 12/30 | 1/10 | 3/10 | 20/20 | 3/12 | **39/82** |
| ours toolv0 (tool JSON) | ours | 10/30 | 0/10 | 8/10 | 17/20 | 3/12 | **38/82** |
| ours r3v0 (R3/teacher) | ours | 12/30 | 0/10 | 6/10 | 17/20 | 3/12 | **38/82** |
| ours exprv0 (A2) | ours | 10/30 | 0/10 | 8/10 | 17/20 | 3/12 | **38/82** |
| Puro-2B-Base | external | 9/30 | 4/10 | 3/10 | 20/20 | 0/12 | **36/82** |
| ours hardv0 (H1) | ours | 7/30 | 1/10 | 7/10 | 18/20 | 3/12 | **36/82** |
| ours 295 | ours | 9/30 | 1/10 | 6/10 | 17/20 | 3/12 | **36/82** |
| ours codev0 (A3 code) | ours | 8/30 | 0/10 | 7/10 | 18/20 | 3/12 | **36/82** |
| ours V10-fmt | ours | 11/30 | 0/10 | 6/10 | 16/20 | 2/12 | **35/82** |
| ours 304 | ours | 7/30 | 0/10 | 7/10 | 18/20 | 2/12 | **34/82** |
| ours 305 | ours | 4/30 | 0/10 | 8/10 | 17/20 | 3/12 | **32/82** |

![HardBench leaderboard](hardbench-leaderboard-20261202.png)

## 观察

- **R1-Distill 在 HardBench 上明显领先**：1.5B 63/82、7B 60/82，arith 28–30/30、table 10/10；代价是 **inject 5/10 和 0/10**、**agent 0/12**。
- **我们的 1.5B 臂在 arith/table 仍弱**：A2 表达式规划只到 10/30（直接答；tool 模式 16/30），table 0/10（tool 模式 10/10）。
- **Puro-2B-SFT（我们的 295 配方）**：610 语义 444/500 语义 357（同尺远高于 1.5B），但 HardBench 只有 39/82——大底座+我们的 SFT 能拉 610，拉不动这套硬行为题。
- **inject 是 R1 的短板**：R1-7B 0/10，R1-1.5B 5/10；我们的安全训练臂（305 8/10）反而在这里更强。