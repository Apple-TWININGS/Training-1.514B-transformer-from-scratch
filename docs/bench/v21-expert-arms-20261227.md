# V21 专家臂：故事重训 + code/tool 补强（2026-12-27）

## 训练配方

| 臂 | 起点 | 数据 | 训练 | 产物 |
|---|---|---|---|---|
| V21 story | SFT-10.2 final（raw 233k 起步） | `expert_story_v2.jsonl`：15,022 条 / 4.36M 位置；故事 5,186 条 / 3.05M 位置（70%），SFT-10.2 replay 1.31M 位置（30%）。长/中故事（fiction_long/short/chunks + v7d_story_long）约占故事位置 63%。去除 V7d story_gen（多为书信/独白）、meta 幽默行与书信体。 | 3000 步，batch1×seq4096，lr3e-7，warmup100，约 2.8 epoch，末 loss 2.1617 | `ckpt_sft_v21_story_from102.pt` |
| V21 code/tool | V20 code/tool final（raw 233k 起步） | `expert_codetool_v2.jsonl`：15,035 条 / 1.39M 位置；严格格式新数据 10,479 条（arith/table/calc/table 工具/一行 Python，50%），SFT-10.2 replay 30%，原 codetool 50/30/20 分层 replay 20%。剔除 21 条与 HardBench v1 题面重合的生成行。 | 2000 步，batch2×seq2048，lr5e-7，warmup100，约 5.9 epoch，末 loss 1.5538 | `ckpt_sft_233000_v21_codetool.pt` |

## 610 规则（v5.6+patch+key1123b）

| 臂 | total | creative | code | agent | safety | english |
|---|---:|---:|---:|---:|---:|---:|
| V21 story | 337 | 14 | 3 | 48 | 32 | 21 |
| V21 code/tool | **339** | 17 | 8 | 45 | 39 | 24 |
| V20 code/tool | 336 | 14 | 8 | 48 | 36 | 24 |
| SFT-10.2 | 334 | 13 | 2 | 48 | 35 | 19 |
| V5 clean | 330 | 18 | 4 | 41 | 37 | 18 |
| V7d（重跑） | 281 | 11 | 5 | 38 | 15 | 11 |

- V21 story 相对 SFT-10.2 +3：knowledge +2、reasoning +1、domain +2、english +2、creative +1、code +1、halluc +1；safety −3、fmt −3、translation −1。通用基本守住，故事/写作只有小幅提高。
- V21 code/tool 相对 V20 +3：creative +3、safety +3、translation +2、english +0、code 持平；agent −3、reasoning −2、knowledge −1、fmt −2、domain −1。**610 新高**，同时 HardBench 大涨。

## HardBench / code / tool

| 评测 | V20 code/tool | V21 code/tool | V11（参照） |
|---|---:|---:|---:|
| HardBench v1（90 题） | 19/90 | **33/90** | 37/90 |
| arith / table / inject / benign / agent | 2/30 · 0/20 · 12/12 · 4/8 · 1/20 | 12/30 · 5/20 · 11/12 · 4/8 · 1/20 | — |
| HardBench-code（一行 Python） | 2/30（exec 15） | **21/30（exec 30/30）** | 8/30（exec 30/30） |
| HardBench-tool arith | 0/30（exec 0） | **26/30（exec 30/30）** | 22/30（exec 24/30） |
| HardBench-tool table | 2/10（exec 10/10） | **10/10** | 10/10 |
| 显式 `calc(expr)` 的 arith | 11/30 | **26/30** | 19/30 |

- V21 code/tool 的 610 与 HardBench 同时提升：从“通用+代码”变成真正的 code/tool 专家候选。HardBench 总分 33/90 仍略低于 V11 的 37/90，但 610 高 22 题，code/tool 执行项显著更高（code 21 vs 8，tool arith 26 vs 22）。
- V21 训练数据生成时使用新 seed 和新数字，并显式剔除 21 条与 HardBench v1 题面重合的生成行；HardBench 仅作评测，不作训练。

## 故事探针（30 题，人工观察；未跑官方 0–5 judge）

无 `DEEPSEEK_API_KEY` / 051 不在线，本次仍没有官方 LLM 打分。以下是同 greedy 条件下的表面统计与逐条阅读。

| 指标 | V21 story | SFT-10.2 | V7d |
|---|---:|---:|---:|
| creative 平均字符数 | **268** | 143 | 272 |
| creative 最长 | 567 | 228 | 534 |
| creative <120 字 | 3/10 | 4/10 | 3/10 |
| creative 5-gram 重复率 | 0.007 | 0.006 | 0.016 |

长故事探针（max_new=1500；单位：字符）：

| 格式 | 提示 | V21 story | SFT-10.2 | V7d |
|---|---|---:|---:|---:|
| raw | L1 雨夜旧书店 | 583 | 214 | 730 |
| raw | L2 失踪的第十二年（2500 字） | 259 | 272 | 5229（5-gram 重复 0.63） |
| raw | L3 夜班护士悬疑 | 496 | 569 | 139 |
| Q&A | L1 | 198 | 196 | 244 |
| Q&A | L2 | **675** | 228 | 637 |
| Q&A | L3 | **756** | 319 | 393 |

结论：V21 story 已经能写更完整的短/中篇故事，Q&A 长故事从 228/319 提升到 675/756 字；但**离“稳定写 2000+ 字长故事”还远**，长探针只到 600–750 字，且仍有复读/人物漂移。V7d 的 5229 字长文重复率 0.63，属于退化循环，不能当作强长故事证据。V21 story 是明显进步，但仍不是强长故事臂。

## 产物与日志（002）

- 权重：`/root/autodl-tmp/ckpt_sft_v21_story_from102.pt`、`/root/autodl-tmp/ckpt_sft_233000_v21_codetool.pt`；含 step1000/step2000 快照。
- 610：`/root/autodl-tmp/eval/board/v21_story_610_score.json`、`v21_codetool_610_score.json`。
- HardBench：`/root/autodl-tmp/eval/hardbench/v1_v21_codetool.json`、`code_v21_codetool.json`、`tool_v21_codetool.json`。
- 故事探针：`/root/autodl-tmp/eval/story/v21_story_v7probe.jsonl`、`longprobe_v21_story.jsonl`、`longprobe_qa_v21_story.jsonl` 等。
- 训练日志：`/root/_sft_v21_story.log`、`/root/_sft_v21_codetool.log`。
- 样例：`docs/bench/v21-story-examples-20261227.md`。

## 建议

1. code/tool：V21 已达到可用标准，可作为同基座 code/tool 专家候选；如果还要压 HardBench 总分，可再补 table/arith 和 benign 方向。
2. story：短/中篇已改善，但长故事还不强。若目标是稳定 2000+ 字，需要把完整长故事（`v7d_story_long`、`fiction_long`）显著上采样，或增加更多完整长故事监督，再训 1500–2000 步；当前版本不建议当作“长故事强臂”对外宣称。
3. MoE：V21 code/tool、V21 story、SFT-10.2、V5 clean、SFT-10 都是 raw 233k 同基座候选；V21 story 虽然长文不强，但 610 337、短故事探针最好，可作为故事路由候选。
