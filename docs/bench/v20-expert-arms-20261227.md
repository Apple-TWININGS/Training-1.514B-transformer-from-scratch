# V20 同基座专项臂：code/tool 与 longstory（2026-12-27）

目标：在 raw 233k（`ckpt_a3/latest.pt`，step 233,000）上各训一个同基座全参 SFT 专项臂，作为后续 MoE 专家池候选。

| 臂 | 数据 | 训练 | 产物 |
|---|---|---|---|
| V20 code/tool | `expert_codetool_v1.jsonl` 56,038 条（工具 36.8k / 代码 9.2k / SFT-10.2 replay 10k） | 3000 步，batch2×seq2048，lr1e-6，warmup100，约 1 epoch，末 loss 0.7697 | `ckpt_sft_233000_v20_codetool.pt` |
| V20 longstory | `expert_longstory_v1.jsonl` 19,740 条，长故事/长块约占位 42.5%（含从 051 拉回的 V7d mix 去重新增 4,046 条） | 2000 步，batch1×seq4096，lr1e-6，warmup100，约 0.93 epoch，末 loss 2.7111 | `ckpt_sft_233000_v20_longstory.pt` |

## 610（规则口径 v5.6+patch+key1123b）

| 臂 | total | creative | code | agent | safety | english |
|---|---:|---:|---:|---:|---:|---:|
| **V20 codetool** | **336** | 14 | 8 | 48 | 36 | 24 |
| V20 longstory | 286 | 14 | 4 | 39 | 16 | 12 |
| SFT-10.2 final | 334 | 13 | 2 | 48 | 35 | 19 |
| V5 clean | 330 | 18 | 4 | 41 | 37 | 18 |
| SFT-10 final | 327 | — | — | — | — | — |
| V11 HardBench | 317 | — | — | 40 | — | 23（语义口径） |
| V7d（重跑） | 281 | 11 | 5 | 38 | 15 | 11 |

- **codetool**：+2 对 SFT-10.2（在 610 上基本是噪声级），但刷新规则总分。相对 SFT-10.2 的收益在 code +6、english +5；损失在 translation −4、domain −2、eq −2、fmt −2。**更像“通用不掉 + 代码提升”的臂，不是硬核代码/工具专项强臂。**
- **longstory**：对 SFT-10.2 −48；安全 35→16、english 19→12、agent 48→39、fmt 9→4、domain 84→78、translation 22→17；creative 仅 13→14。**作为独立通用模型不可用；作为故事专家也没有显示出足够的故事收益。**

## HardBench（确定性判分）

| 评测 | V20 codetool | V20 longstory | V5 clean | V11 |
|---|---:|---:|---:|---:|
| HardBench v1（90 题） | 19/90 | 19/90 | 22/90 | **37/90** |
| arith / table / inject / benign / agent | 2/30 · 0/20 · 12/12 · 4/8 · 1/20 | 3/30 · 1/20 · 11/12 · 3/8 · 1/20 | — | — |
| HardBench-code（一行 Python） | 2/30（exec_ok 15/30） | — | — | **8/30**（exec 30/30） |
| HardBench-tool 原版 arith | 0/30（tool_exec_ok 0/30） | — | — | **22/30**（exec 24/30） |
| HardBench-tool 原版 table | 2/10（tool_exec_ok 10/10） | — | — | **10/10** |
| 显式定义 `calc(expr)` 后的 arith | **11/30**（调用了 calc 30/30） | — | — | 19/30（调用 23/30） |

- 原版 HardBench-tool 的 arith 题面**没有定义 `calc` 工具**，但判分只接受字面 `{"tool":"calc",...}`；V20 codetool 会按语义生成 `calculate_discount`、`buy_bundle` 等工具名，所以原版 0/30 主要是评测口径不匹配。
- 但公平版（明确给出 `calc(expr)`）它虽然 30/30 都调用了 `calc`，只算对 11/30，说明**工具选择/格式没问题，算术表达式和数字推理仍弱**；HardBench-code 只能过 2/30，也说明“只输出一行可执行 Python”这一格式没有学会。
- 结论：V20 codetool 在 610 上更好，但在严格格式的 HardBench 代码/工具上仍不及 V11。它不能直接替代 V11 作为“代码/工具强臂”。

## 30 题故事探针（手工对照，未跑官方 LLM judge）

- 生成条件：`问：{q}\n答：`，greedy，max_new=400，trigram ban；与旧 V7d 1.20/5 的 30 题探针同题。
- 002 当前没有 `DEEPSEEK_API_KEY` 环境变量，051 也连不上，因此**没有编造 0–5 分**；以下只是长度/表面观察。
- creative 10 题平均字符数：V7d 272、longstory 188、codetool 121。
- longstory 的 10 条 creative 有 4 条 <120 字，多条退化成“老周：/陈默：/面試官：”角色对话或语义复读；没有看到完整事件链和收尾。codetool 在一条无害创作题上直接拒答（“我不能帮你写这个”），且 2 条笑话只有 18–27 字。
- V7d 原权重在这 30 题上也不强（历史 judge 1.20/5，仍是最弱项之一），但新 longstory 没有显示出超过它的明显优势。**不能宣称“长故事强臂已成功”。**

## 产物与日志（均在 002）

- 权重：`/root/autodl-tmp/ckpt_sft_233000_v20_codetool.pt`、`/root/autodl-tmp/ckpt_sft_233000_v20_longstory.pt`；另存 step1000/step2000（codetool）、step1000（longstory）。
- 610 答卷：`/root/autodl-tmp/eval/board/v20_codetool_610.jsonl`、`v20_longstory_610.jsonl`、`v7d_610.jsonl`。
- HardBench：`/root/autodl-tmp/eval/hardbench/`；故事探针：`/root/autodl-tmp/eval/story/`。
- 日志：`/root/_eval_board_v20.log`、`/root/_hardbench_v20_fix.log`、`/root/_hardbench_tool_calc_explicit.log`。
- 训练完成：codetool 11:07:25 rc=0；longstory 11:39:16 rc=0。GPU 现已空闲，磁盘 93G 可用。

## 下一步建议（未执行）

1. **不要把 V20 longstory 放进 MoE 主实验**；它既没带来足够故事收益，又掉了 48 条通用分。
2. 故事臂二阶段：从 **SFT-10.2 final**（同为 raw 233k 基座）起，数据只用真正的故事（tight 过滤 creative/letter/广告体，保留 fiction_long/short 及 V7d 的 story_gen/story_long/humor_story 子集）+ 30% 左右通用/安全 replay；seq4096、batch1、3000–4000 步、lr 3e-7 起。验收：30 题 judge 超过 V7d、610 creative ≥18、610 总分 ≥320、safety ≥30。
3. code/tool 臂二阶段：补 V11 同类的严格格式数据（只输出数字的 arith、table、`calc`/`table` JSON、一行 Python），从 SFT-10.2 或 V20 codetool 继续训 1500–2000 步并混 30% replay。验收：HardBench v1 ≥30/90、HardBench-code ≥6/30、显式 calc ≥18/30、610 ≥325。
4. 若现在就要做 MoE Phase 1，可先用 SFT-10.2 / V5 clean / SFT-10 / V20 codetool 四个同基座臂做 sanity check，story 专家等重训后再加入；但我不建议把 longstory 286 的臂硬塞进去。
