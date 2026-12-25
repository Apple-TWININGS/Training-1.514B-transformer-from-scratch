# Laniakea-1.5B：从零训练的 1.5B Transformer

1.51B 参数的现代 decoder（d=2304、28 层、16 头、4 KV 头、SwiGLU 5120、RoPE、QK-norm、tied embedding、4096 上下文），从零在 2×A800 上训练。English README: [`README.md`](README.md)。

## 当前状态 — 2026-12-25

| 方向 | 结果 |
|---|---|
| **基座 / CPT** | raw 233k 基座；**V19 2.5B 知识 CPT 已完成**（最终 step **245,716**，累计 48.31B token，2×A800）。base CMMLU 全量 **24.97%**。 |
| **CMMLU 全量最佳** | **V19 SFT-2 = 3,229 / 11,582（27.88%）**；V16 3,197（27.60%）、V15 2,934（25.33%）、V14 2,916（25.18%）。base→SFT-2 +2.91pp；40% 目标未达到。 |
| **610 规则最高** | **SFT-10.2 final（step 6000，raw 233k）= 334 / 610（54.8%）**，`judge_v5` 同口径下 **V5 clean = 330 / 610**。配对：SFT 独对 54 / V5 独对 50，exact McNemar **p=0.769**——这是新的点估计，不是统计上稳赢。 |
| **SFT-10.2 quick eval** | CMMLU-335 **91/335**（V5 clean 91）；GSM8K-100 **12/100**（V5 clean 15）。step 1000 有 CMMLU 97 / GSM 17，但 610 只有 326。 |
| **SFT-10.1 修复** | 从 step8000 起，62,648 条定向 safety/EQ/creative 修复；最好 610 **331**（step1200；CMMLU 86、GSM 14）；未采用。 |
| **最佳语义 / 合规** | **V5 clean**：610 clean **规则 330 / 语义 361**；pilot **24/50**；GSM8K-100 15%；newbench 21/80。仍是语义/短答合规候选；SFT-10.2 没有语义重打分。 |
| **代码/工具** | **V11 HardBench**：HardBench v1 **37/90**；tool arith **22/30**、table **10/10**；code 正确 8/30、执行 30/30；610 317/348。 |
| **故事** | **V7d**：故事 judge **1.20/5**（故事臂最佳）。 |
| **小模型 pilot 50** | V5 24/50、V11 27/50、V7d 23/50；CMMLU-335：91/90/90；GSM8K-100：15% / 12% / 19%。 |
| **V19 CPT 数据** | 新料 **1.664B**（reasoning 699M、English 468M、百科 497M）+ 旧 clean **0.836B**（wiki 695M、code 80M、math 30M、en 20M、multicode 11M）= **2.5B**；所有桶 <1 遍。 |
| **发布** | 尚未 HF release；V5 clean 是 clean 短答/合规候选，SFT-10.2 final 是新的 610 规则候选。 |

> 2026-12-25 更新：SFT-10.1 定向修复与 SFT-10.2 全量重训均已完成。SFT-10.2 final 是新的 610 规则点估计（**334 vs V5 clean 330**），CMMLU 打平（91）但 GSM8K 较低（12 vs 15）；610 的差异在统计上不显著（p=0.769）。V19 SFT-2 仍是 CMMLU 官方全量最佳（27.88%）；SFT-3 完成但只有 87/335，未采用。完整账本：[`SFT-10 报告`](docs/audit/sft10-1-sft10-2-20261225.md)、[`SFT账本-20261216.md`](docs/sft/SFT账本-20261216.md)、[`V19 SFT`](docs/sft/sft-v19-cmmlu-20261223.md)。

## 主要能力
- **610 综合、工具与推理**：SFT-10.2 final **334/610**（`judge_v5` 规则口径）；agent 48/125、reasoning 17/47、translation 22/30。相对 V5 clean 的主要增益是 agent +7、reasoning +3、translation +2。
- **短答与合规**：V5 clean（610 clean 330 规则 / 361 语义）；仍是语义/合规更好的版本（creative 18/30 vs 13/30，code 4/25 vs 2/25）。
- **代码与工具**：V11 HardBench（37/90；工具算术/表格、可执行代码）。
- **故事/创作**：V7d（1.20/5）。
- **CMMLU**：V19 SFT-2 官方全量 **27.88%**（V16 27.60%）；40% 目标仍未达到。
- **指令遵循 / JSON / 产品任务**：pilot 50 产品维 6–8/10。

## 会议可用的关键发现（节选）

从 2026-12 运行记录里挑出的高信号结论，完整历史见归档。

1. **评测口径本身就是结果的一部分。** 同一个 V14，CMMLU 335 子集为 29.0%，官方 11,582 题 zero-shot 只有 **25.18%**，差 3.8 个点；现在全量官方协议才是主口径，子集只做快速冒烟测试。
2. **Prompt 格式对齐有用，但单做知识 CPT 没到 40%。** V14 → V15（1 万条生成 MCQ SFT）：25.18% → 25.33%（+0.15pp）；V15 → V16（同样题目改成官方 zero-shot 模板，1,200 步）：**25.33% → 27.60%（+2.27pp，+263 题）**。V19 2.5B 知识 CPT 的 SFT 前 base 为 **24.97%**；两阶段 SFT 后 **27.88%**（3,229/11,582），仅比 V16 高 0.28pp。格式有效，但知识缺口仍大。
3. **EOS 正常不等于语料干净。** 一轮清洗后每个 shard 都以 EOS 结尾、无空文档；但 `subject` 仍有 **85.4% 文档被 1,000–1,024 token 硬切**、54% 英文为主，第二轮直接整桶丢弃。数据契约因此改为同时检查语义完整性和语言比例。
4. **两轮审计会实质改变配比。** 知识 CPT 池从 **3.226B → 2.149B（保留 66.6%）**：剔除判决/PII 图书子集、跨文件拼接代码、表格/题解碎片、危险网页；wiki 重做扩展尾段截断、markup 清洗、繁简统一和去重。最终仍足够 0.8B 训练，三个 profile 均 <1 遍（0.68 / 0.24 / 0.19）。
5. **评测独立性是硬闸门。** 现在必须做 exact/near/contain 去泄漏：早期一个 SFT mix 曾含 11 条 610 原题 + 1 条 fact-227 原题，清理后才使用 clean 榜。另加了 50 题五维 pilot（知识/推理/安全/写作/产品），用来发现单一总分掩盖的问题。
6. **新料必须过内容 QA，不能只看 EOS。** CWT2.0-HQ 新增的 0.25B 在 20 篇抽检中抽到真实法院文书（姓名、生日、住址等 PII），整桶剔除；old mnbvc 二次过滤后新抽检仍有约 30% 软广，整桶不用；`new_encyclopedia` 过滤试卷/个人总结丢 0.9% token；旧代码 mask license/password 行。V19 没有任何桶超过 1 遍（小桶 0.07–0.13）。
7. **不要拿 family best 当单模型成绩。** 外部结果来自不同 arm/prompt（C-Eval、GSM8K、MATH、MBPP、BFCL、IFEval、BBH），只是诊断画像，不是同一个 checkpoint 的分数。
8. **比较差距前先给两边重打分。** 旧语义口径 V5 clean 是 361，而最早的 SFT-10 final 是 327；拿缓存的 V5 clean 答案过同一个 `judge_v5` 规则打分只剩 **330**，只比 SFT-10 final 高 3 题（p=0.85）。不同 ruler 不可混用。SFT-10.2 final 的 334 对 V5 clean 的 330 也是 p=0.769、CMMLU 打平、GSM8K 更低；只能作为新的点估计，不能说全面胜出。
9. **缺掉的 safety/EQ 桶和人格串味是数据问题，不是规模问题。** E API 有 24,652 条 unique 的 safety/EQ/crisis 数据，SFT-10 之前完全没收。从 step8000 做定向修复（SFT-10.1，62,648 条）后，最好 checkpoint 的 EQ 到 18/18、agent 到 47，但 quick eval 下降。清洗后的全量重训（SFT-10.2，307,680 条：safety/EQ ×3、creative ×2、去名字/人格串味）达到 **610=334**，用 creative/code 换来了 agent/reasoning/translation。配比始终是多目标取舍，不是一个可单独最大化的标量。

证据：[`V16 CMMLU`](docs/bench/v16-cmmlu-20261221.md)、[`第二轮 wiki 清洗`](docs/data/cpt800m-round2-wiki-clean-20261221.md)、[`清洗/复审报告`](docs/data/cpt800m-clean-audit-knowledge-20261221.md)、[`SFT-10 审计`](docs/audit/sft10-1-sft10-2-20261225.md)。

## 评测口径
- **610 clean**：内部回归榜。当前主口径为 `judge_v5` 规则分，旧语义分单独报告：规则最高 **SFT-10.2 final 334/610**；V5 clean 规则 330 / 语义 361。
- **small-model pilot 50**：知识/推理/安全/写作/产品各 10 题，确定性 + rubric。
- **CMMLU 全量**：官方 67 科、11,582 题、官方 zero-shot prompt；结果在 051 的 `v14/v15/v16_cmmlu_full.jsonl`。
- **外部小集**：CMMLU-335 子集、GSM8K 前 100，仅用于快速对比，不等于官方全量。
- **HardBench / tool / code**：见 [`v11-hardbench-20261217.md`](docs/bench/v11-hardbench-20261217.md)。

## V19 知识 CPT（2.5B，2026-12-21→23）
- 训练数据：`cpt_v19_mix`；**2.5B 采样权重** = 新 reasoning 698.8M + 新 English 467.8M + 过滤后百科 497.4M + 旧 clean wiki 695.0M + 旧 core code 80M + 旧 math 30M + 旧 en 20M + 旧 multicode 11M。
- 新料审计：OpenMathReasoning cot 698.8M（62,824 篇）；FineWeb-Edu 467.8M（226,836 篇）；新百科 497.4M（zh_edu 422.4M + zhwiki 79.1M；zhwiki 真正新增仅 0.079B）；CWT 0.25B 因 PII 剔除；old mnbvc 因软广残留剔除；代码 license/password 行已 mask。
- 训练：raw 233k 基座 → **step 245,716**（+12,716 步），196,608 token/步，lr 2e-5，warmup 200（RELWARM 5e-6→2e-5），末段 10% 衰减到 1e-6，2×A800 约 18.46k tok/s。
- base CMMLU 全量：**2,892/11,582 = 24.97%**。
- 报告：[`V19 QA20`](docs/data/cpt-v19-qa20-20261221.md)、[`百科过滤`](docs/data/cpt-v19-encyclopedia-filter-20261221.md)、[`mnbvc/代码清洗`](docs/data/cpt-v19-mnbvc-code-clean-20261221.md)、[`新料审计`](docs/data/cpt-new-reasoning-20261221.md)。

## V20 SFT 数据（2026-12-22）
- `002:/root/autodl-tmp/sft_v20/`：`stage1_general.jsonl` **201,257** 行；`stage2_cmmlu_official.jsonl` **12,977** 行；`unified.jsonl` **212,954** 行。
- 新增：IFEval/格式 **713** 条（独立校验全过）+ 旧 297 = 1,010；函数签名代码 **500** 条（500/500 tests 过）；ToolACE **4,800** 条（4,200 调用 + 600 不调用；BFCL v3 simple 题面/函数名 overlap 0）。
- SFT-1：1,500 步、lr 1e-6；SFT-2：1,200 步、lr 4e-7；SFT-3：2,400 步、lr 2e-7（已完成；CMMLU-335 87/335，低于 SFT-2 的 94/335，未采用）。
- 报告：[`V20 SFT 合并`](docs/sft/sft-v20-merged-20261222.md)、[`V19 SFT CMMLU`](docs/sft/sft-v19-cmmlu-20261223.md)。

## SFT-10（2026-12-24→25）：同口径复核、定向修复与全量重训

- **同口径基线。** 在 `judge_v5` 下，缓存的 V5 clean 答案是 **330/610**，不是旧语义的 361。原始 SFT-10 final（137k v5 replay + E API 学科 + 9,356 条工具 + 1,510 条 chatfix + 712 条 IFEval；从 raw 233k 起、11,025 步）是 327/610、CMMLU 89、GSM8K 12；最好中间点是 step8000 的 328/89/14。
- **SFT-10.1 — 定向修复。** 从 SFT-10 step8000 起，62,648 条：E API 之前漏收的 24,652 条 safety/EQ/crisis，全收；6,000 条 `e_creative`；32,000 条清洗后的 replay；删除旧的劣质 safety/empathy 桶和约 1,050 条 persona/名字行。2,357 步，lr 3e-7。最好 checkpoint **step1200 = 331/610**，CMMLU 86、GSM 14（final 328/87/13）。新料 56 条抽样 LLM 审计 55/56 过；与 610 的 exact 和 4-gram≥0.80 近似重叠为 0。因 quick eval 没恢复，未采用。
- **SFT-10.2 — 从 raw 233k 全量重训。** 307,680 行（248,182 个 unique prompt；52.38M token）：清洗后的 SFT-10 全量 223,530 行 + 24,652 条 E safety/EQ ×3 + 10,194 条 `e_creative` ×2；去除名字/人格串味，并删掉 2 条已知 replay 近似题。6,000 步、batch 2×2048、lr 1e-6、末 loss 1.9589。

| checkpoint | 610 | CMMLU/335 | GSM8K/100 |
|---|---:|---:|---:|
| V5 clean | 330 | 91 | 15 |
| SFT-10.2 step1000 | 326 | **97** | **17** |
| step2000 | 331 | 83 | 11 |
| step3000 | 334 | 87 | 11 |
| step4000 | 333 | 92 | 10 |
| step5000 | 333 | 92 | 11 |
| **final step6000** | **334** | **91** | 12 |

- **最终读法。** SFT-10.2 final 是新的 610 点估计（比 V5 clean +4），CMMLU 打平；但 GSM8K 更低，610 配对 exact McNemar 为 p=0.769（SFT 独对 54 / V5 独对 50），CMMLU 35/35 p=1.0，GSM8K 8/11 p=0.648。相对 V5 clean：agent +7、reasoning +3、translation +2，halluc/fmt/english 各 +1；creative −5、code −2、safety −2、knowledge −2。610 的增益在噪声内，不能写成全面提升。
- **没有使用坏答案 SFT、纠错对 SFT 或 DPO。** 权重：`/root/autodl-tmp/ckpt_sft_v102_full.pt`；数据：`/root/autodl-tmp/sft_v20/sft10_2_full_mix_v1.jsonl`；本地日志：`logs/sft101-20261225/`、`logs/sft102-20261225/`。完整审计：[`sft10-1-sft10-2-20261225.md`](docs/audit/sft10-1-sft10-2-20261225.md)。

## 外部诊断（family best-per-benchmark，不是单一模型）
| Benchmark | arm | 结果 |
|---|---|---:|
| C-Eval val 0-shot（1,346） | V16 | 349（25.93%） |
| GSM8K full（1,319） | V15 | 180（13.65%） |
| MATH-500 | V15 | 20（4.00%） |
| MBPP sanitized（427） | V11 | 5（1.17%） |
| BFCL v3 simple（400） | V11 | 246（61.50%） |
| IFEval strict（541） | V16 | 49（9.06%） |
| BBH fixed 540 | V15 | 129（23.89%） |

## 文档
- 榜单：[`board_merged.png`](docs/bench/board_merged.png)、[`V5 clean 610`](docs/bench/board610_v5clean_20261217.md)
- CMMLU：[`V14`](docs/bench/v14-bench-sft-20261221.md)、[`V15`](docs/bench/v15-cmmlu-20261221.md)、[`V16`](docs/bench/v16-cmmlu-20261221.md)
- Pilot：[`smallmodel-pilot-v1`](docs/bench/smallmodel-pilot-v1/README.md)
- SFT-10：[`SFT-10.1/10.2 审计`](docs/audit/sft10-1-sft10-2-20261225.md)
- 语料：[`cpt800m-clean-20261221.md`](docs/data/cpt800m-clean-20261221.md)、[`cpt800m-round2-wiki-clean-20261221.md`](docs/data/cpt800m-round2-wiki-clean-20261221.md)
- 账本：[`SFT账本-20261216.md`](docs/sft/SFT账本-20261216.md)；模型卡 [`MODEL_CARD.md`](docs/MODEL_CARD.md)
- 部署：[`docs/deploy/k8s.md`](docs/deploy/k8s.md)
- 更早历史：[`_archive-README-20261221.zh.md`](docs/_archive-README-20261221.zh.md)

## 许可证
见 [`LICENSE`](LICENSE)。

## 致谢
夜神月GSK 定方向与评测口径；DeepSeek Agent 负责训练、评测、数据审计和工程实现。
