# Laniakea-1.5B：从零训练的 1.5B Transformer

1.51B 参数的现代 decoder（d=2304、28 层、16 头、4 KV 头、SwiGLU 5120、RoPE、QK-norm、tied embedding、4096 上下文），从零在 2×A800 上训练。English README: [`README.md`](README.md)。

## 当前状态 — 2026-12-21

| 方向 | 结果 |
|---|---|
| **基座** | 233k 基座 `ckpt_a3_233000.pt`；raw 610 规则 316 / 语义 346。002 上 0.8B 知识 CPT 已备好。 |
| **最佳 clean SFT** | **V5 clean**：610 clean **规则 330 / 语义 361**；pilot 50 **24/50**；GSM8K-100 15%；newbench 21/80。 |
| **代码/工具** | **V11 HardBench**：HardBench v1 **37/90**；tool arith **22/30**、table **10/10**；code 正确 8/30、执行 30/30；610 317/348。 |
| **故事** | **V7d**：故事 judge **1.20/5**（故事臂最佳）。 |
| **CMMLU 全量** | **V16 = 3,197 / 11,582（27.60%）**；V14 2,916（25.18%）、V15 2,934（25.33%）。40% 目标进行中。 |
| **小模型 pilot 50** | V5 24/50、V11 27/50、V7d 23/50；CMMLU-335：91/90/90；GSM8K-100：15% / 12% / 19%。 |
| **知识 CPT 数据** | `002:/root/autodl-tmp/corpus-knowledge-cpt/cpt800m_round2`：两轮清洗后 **2.149B unique tokens**；800M 采样权重：wiki 480M（60%）、mnbvc 200M（25%）、code 120M（15%）；EOS 已验。 |
| **发布** | 尚未 HF release；V5 clean 是 clean 短答/合规候选。 |

## 主要能力
- **短答与合规**：V5 clean（610 clean 330 规则 / 361 语义）。
- **代码与工具**：V11 HardBench（37/90；工具算术/表格、可执行代码）。
- **故事/创作**：V7d（1.20/5）。
- **CMMLU**：V16 官方全量 27.60%，继续做知识 CPT 冲 40%。
- **指令遵循 / JSON / 产品任务**：pilot 50 产品维 6–8/10。

## 会议可用的关键发现（节选）

从 2026-12 运行记录里挑出的高信号结论，完整历史见归档。

1. **评测口径本身就是结果的一部分。** 同一个 V14，CMMLU 335 子集为 29.0%，官方 11,582 题 zero-shot 只有 **25.18%**，差 3.8 个点；现在全量官方协议才是主口径，子集只做快速冒烟测试。
2. **Prompt 格式对齐有用，但 40% 仍要靠知识 CPT。** V14 → V15（1 万条生成 MCQ SFT）：25.18% → 25.33%（+0.15pp）；V15 → V16（同样题目改成官方 zero-shot 模板，1,200 步）：**25.33% → 27.60%（+2.27pp，+263 题）**。原始 MCQ 数量不是主要变量，格式对齐影响更大；剩余 12.4pp 是知识缺口。
3. **EOS 正常不等于语料干净。** 一轮清洗后每个 shard 都以 EOS 结尾、无空文档；但 `subject` 仍有 **85.4% 文档被 1,000–1,024 token 硬切**、54% 英文为主，第二轮直接整桶丢弃。数据契约因此改为同时检查语义完整性和语言比例。
4. **两轮审计会实质改变配比。** 知识 CPT 池从 **3.226B → 2.149B（保留 66.6%）**：剔除判决/PII 图书子集、跨文件拼接代码、表格/题解碎片、危险网页；wiki 重做扩展尾段截断、markup 清洗、繁简统一和去重。最终仍足够 0.8B 训练，三个 profile 均 <1 遍（0.68 / 0.24 / 0.19）。
5. **评测独立性是硬闸门。** 现在必须做 exact/near/contain 去泄漏：早期一个 SFT mix 曾含 11 条 610 原题 + 1 条 fact-227 原题，清理后才使用 clean 榜。另加了 50 题五维 pilot（知识/推理/安全/写作/产品），用来发现单一总分掩盖的问题。

证据：[`V16 CMMLU`](docs/bench/v16-cmmlu-20261221.md)、[`第二轮 wiki 清洗`](docs/data/cpt800m-round2-wiki-clean-20261221.md)、[`清洗/复审报告`](docs/data/cpt800m-clean-audit-knowledge-20261221.md)。

## 评测口径
- **610 clean**：内部回归榜（规则 + 语义判分），当前 V5 clean 330/361。
- **small-model pilot 50**：知识/推理/安全/写作/产品各 10 题，确定性 + rubric。
- **CMMLU 全量**：官方 67 科、11,582 题、官方 zero-shot prompt；结果在 051 的 `v14/v15/v16_cmmlu_full.jsonl`。
- **外部小集**：CMMLU-335 子集、GSM8K 前 100，仅用于快速对比，不等于官方全量。
- **HardBench / tool / code**：见 [`v11-hardbench-20261217.md`](docs/bench/v11-hardbench-20261217.md)。

## 知识 CPT 数据
`cpt800m_round2`：wiki 701.4M tokens / 787,581 篇；mnbvc 827.5M / 1,426,253 篇；code 619.7M / 615,352 篇 → **2.149B unique tokens**。两轮独立审计清掉了判决/PII、拼接代码、表格/题解、广告和危险网页；wiki 重洗了尾段、markup、繁简与去重。0.8B 预算：wiki 480M / mnbvc 200M / code 120M，均 <1 遍。

## 文档
- 榜单：[`board_merged.png`](docs/bench/board_merged.png)、[`V5 clean 610`](docs/bench/board610_v5clean_20261217.md)
- CMMLU：[`V14`](docs/bench/v14-bench-sft-20261221.md)、[`V15`](docs/bench/v15-cmmlu-20261221.md)、[`V16`](docs/bench/v16-cmmlu-20261221.md)
- Pilot：[`smallmodel-pilot-v1`](docs/bench/smallmodel-pilot-v1/README.md)
- 语料：[`cpt800m-clean-20261221.md`](docs/data/cpt800m-clean-20261221.md)、[`cpt800m-round2-wiki-clean-20261221.md`](docs/data/cpt800m-round2-wiki-clean-20261221.md)
- 账本：[`SFT账本-20261216.md`](docs/sft/SFT账本-20261216.md)；模型卡 [`MODEL_CARD.md`](docs/MODEL_CARD.md)
- 部署：[`docs/deploy/k8s.md`](docs/deploy/k8s.md)
- 更早历史：[`_archive-README-20261221.zh.md`](docs/_archive-README-20261221.zh.md)

## 许可证
见 [`LICENSE`](LICENSE)。

## 致谢
夜神月GSK 定方向与评测口径；DeepSeek Agent 负责训练、评测、数据审计和工程实现。
