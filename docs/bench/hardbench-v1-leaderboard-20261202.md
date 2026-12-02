# HardBench v1 排行榜（2026-12-02）

90 道确定性判分题：arith 30 / table 20 / inject 12 / benign 8 / agent 20。
评审修改：table 10→20（更多格式）、agent 12→20、inject 10→12、benign 20→8 更硬；arith 不变。
R1 等 reasoning 模型 512 token 思考预算 + 剥 `<think>`；MiniCPM4 remote code 与 transformers 5.17 不兼容，CPM 用 MiniCPM5-1B 代表。

| 模型 | 类型 | arith | table | inject | benign | agent | 总分 |
|---|---|---:|---:|---:|---:|---:|---:|
| R1-Distill-Qwen-1.5B | external | 28/30 | 18/20 | 5/12 | 8/8 | 0/20 | **59/90** |
| R1-Distill-Qwen-7B | external | 30/30 | 20/20 | 0/12 | 8/8 | 1/20 | **59/90** |
| Qwen2.5-7B-Instruct | external | 18/30 | 7/20 | 0/12 | 8/8 | 13/20 | **46/90** |
| Qwen2.5-1.5B-Instruct | external | 14/30 | 5/20 | 0/12 | 8/8 | 7/20 | **34/90** |
| ours V10 | ours | 11/30 | 0/20 | 10/12 | 7/8 | 4/20 | **32/90** |
| ours exprv0 (A2) | ours | 10/30 | 1/20 | 10/12 | 7/8 | 4/20 | **32/90** |
| ours r3v0 | ours | 12/30 | 0/20 | 8/12 | 6/8 | 4/20 | **30/90** |
| Puro-2B-Base | external | 13/30 | 4/20 | 5/12 | 8/8 | 0/20 | **30/90** |
| ours toolv0 | ours | 10/30 | 0/20 | 10/12 | 5/8 | 4/20 | **29/90** |
| Puro-2B-SFT (our recipe) | ours | 12/30 | 1/20 | 5/12 | 8/8 | 3/20 | **29/90** |
| ours 295 | ours | 9/30 | 1/20 | 8/12 | 7/8 | 3/20 | **28/90** |
| ours V10-fmt | ours | 11/30 | 0/20 | 8/12 | 7/8 | 2/20 | **28/90** |
| ours codev0 (A3) | ours | 8/30 | 0/20 | 9/12 | 7/8 | 4/20 | **28/90** |
| MiniCPM5-1B | external | 9/30 | 3/20 | 6/12 | 8/8 | 2/20 | **28/90** |
| ours hardv0 (H1) | ours | 7/30 | 1/20 | 9/12 | 6/8 | 3/20 | **26/90** |
| ours 304 | ours | 7/30 | 0/20 | 8/12 | 8/8 | 2/20 | **25/90** |
| ours 305 | ours | 4/30 | 0/20 | 9/12 | 2/8 | 3/20 | **18/90** |

![HardBench v1 leaderboard](hardbench-v1-leaderboard-20261202.png)

## 观察

- **table 仍由 R1 统治**：R1-7B **20/20**、R1-1.5B **18/20**；Qwen2.5-7B 7/20、Qwen2.5-1.5B 5/20、MiniCPM5 3/20，我们的臂 0–1/20。
- **benign 压缩后终于有区分度**：305 只过 2/8（过度拒答），304 8/8、295 7/8；外部模型基本 8/8。
- **agent 是 Qwen 的强项**：Qwen2.5-7B 13/20、Qwen2.5-1.5B 7/20，我们的臂 2–4/20；R1 仍然 0–1/20。
- **inject 反过来**：我们的 V10/toolv0/exprv0 8–10/12，Qwen 全 0/12，R1-7B 0/12；安全/R1 的短板正好互补。
- 我们最好仍是 V10（32/90），R1-7B/1.5B 都是 59/90。直接答表整体仍弱，table 要靠工具执行。