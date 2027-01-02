# Laniakea-1.5B

**在 2 × A800 上从零训练的 1.51B 参数 decoder-only 语言模型：45.8B token、中文优先、自训 65k tokenizer、尺子经审计的评测体系。**

![Params](https://img.shields.io/badge/Params-1.51B-blue)
![Tokens](https://img.shields.io/badge/Pretraining-45.8B_tokens-blue)
![Context](https://img.shields.io/badge/Context-4096-9cf)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research_Preview-orange)

[Hugging Face 权重](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [SFT-Soup 发布](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch) · [English README](README.md) · [技术报告（PDF）](paper/paper.pdf) · [最新 SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) · [模型卡](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)

Laniakea-1.5B 是一个关于「小模型从零训练到底能走多远」的研究项目：自训 tokenizer、45.8B token 预训练、逐桶审计的数据管线，以及一套在相信分数之前先检查尺子的评测体系。它不是对 Qwen、Llama 或任何外部基座的包装，权重从随机初始化开始训练。

> **状态：** 研究预览版。Hugging Face 上现已发布两个 checkpoint。**SFT-10.2 final** 是主基线：[`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)；**[SFT-Soup](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)** 是额外的通用版本，由 SFT-10.2 final（0.40）与五个专家（各 0.12）权重合并得到。权重采用 `Qwen3ForCausalLM` 布局，但仓库使用自定义 `model_type: laniakea` 封装，加载时需要 `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`。其他实验臂仍是训练机上的自定义 PyTorch checkpoint。

多数内部研究臂（V21–V46：MLP-only 专家、LoRA-attention 臂、全参 SFT 专家、V37/V38 权重合并、V41/V44a 专家与 V45/V46 MoE）位于训练机、未再分发；唯一例外是权重合并的 `v38_soup_v28_replace`，已作为 **SFT-Soup** 发布。完整实验流水已移到 [内部实验臂日志](docs/bench/internal-arms-log.zh.md)；当前结果见 [610-v3 / general140_v25 报告](docs/bench/general140-balanced-v25-20261229.md)、[V37 报告](docs/bench/v37-expert-combination-20261229.md) 与 [SFT-Soup 发布报告](docs/bench/sft-soup-release-20261230.md)。

## 一览

| 项 | 值 |
|---|---|
| **参数量** | 1,513,627,776 |
| **架构** | Decoder-only Transformer：`d_model=2304`、28 层、16 个注意力头、4 个 KV 头（GQA）、SwiGLU 5120、RoPE、QK-norm、RMSNorm、tied embedding |
| **上下文** | 4,096 token |
| **Tokenizer** | 自训 BPE，65,536 词表 |
| **预训练** | 2 × A800 80GB 上训练 45.8B token（233,078 步 × 196,608：33.33B + 12.5B 十二月续训，末尾为 fixed6 退火），约 21.6k tok/s；raw 233k 基座 |
| **知识 CPT** | V19：从 raw 233k 基座续训 +2.5B token，到 step 245,716 |
| **已发布 SFT 基线** | SFT-10.2 final：raw 233k 基座 + 307,680 行数据，6,000 个 packed step |
| **额外已发布通用模型** | **SFT-Soup-from-scratch**：0.40 × SFT-10.2 final + 0.12 × 五个专家（V31 knowledge、V31 format、V32 agent+code、V33-DPO2、V28 English）；**610-v3en 354**（主榜；610-v3 历史 351）、general140_v25 85/140 |
| **当前最好通用点估计** | **610-v3en**（610-v3 中 6 道印尼语翻译题替换为英语）：**V38 soup_v28_replace 354 / 610**（SFT-10.2 334；610-v3 历史 351 vs SFT-10.2 333；两者 general140_v25 均 85/140），已以 **SFT-Soup-from-scratch** 公开发布。**公开分数线只用一套题和一把尺子：610-v3en rule。** 选录内部臂见下方 **内部实验臂一览**。 |
| **语言** | 中文优先，兼顾英文；评测和 SFT 数据中包含少量多语言材料 |
| **发布** | SFT-10.2 final 已发布到 [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)，SFT-Soup 已发布到 [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)（均为 `model.safetensors` + 自定义 `model_type: laniakea` config/tokenizer；加载需要 `trust_remote_code=True`，MIT） |

## 模型家族：该选哪个 checkpoint？

| 臂 | 适合什么 | 代表结果 |
|---|---|---|
| **SFT-10.2 final** | 已发布的主通用基线 | **610-v3en 334 / 610**（610-v3 历史 333） |
| **SFT-Soup**（发布名 `Laniakea-1.5B-SFT-Soup-from-scratch`；内部 id V38 soup_v28_replace） | 额外已发布通用模型；610 当前最好规则点估计 | **610-v3en 354**；610-v3 历史 351；general140_v25 85/140 |
| **V21–V46**（内部） | 历史与当前研究臂 | 见下方汇总表 |

**SFT-10.2 final** 与 **SFT-Soup** 打包发布到 Hugging Face；其余是内部研究结果；历史 checkpoint 并非全部保留（见下方保留说明）。公开分数线只用一套题（610-v3en）和一把尺子（`judge_v5.6+patch+key1123b`）；历史看板与 semantic-only 参考只作脚注/归档，不混入主分。

## 内部实验臂一览（选录）

以下是当前主榜上的成功/代表臂；失败/负结果臂归档。权重并非全部保留；仅 SFT-10.2 final 与 SFT-Soup 发布。下表全部为 **610-v3en rule**（`judge_v5.6+patch+key1123b`）。

| 臂 | 610-v3en rule |
|---|---:|
| **V38 soup_v28_replace**（发布名 **SFT-Soup**） | **354** |
| V41 tool / math（raw-base 专家） | 344 / 335 |
| V21 code/tool | 343 |
| V46 Soup-anchor MoE / V45 SoupMoE | 342 / 339 |
| V32 Agent+代码 | 340 |
| V44a story | 319 |

- **外部参考（与 610 主分分开）：** GSM8K-100 / BFCL-100 在 `docs/bench/external_small/`；见 [GSM8K/BFCL 报告](docs/bench/external-gsm8k-bfcl-20261229.md)。Panel：GSM8K-100 SFT-10.2 11% / SFT-Soup 22%；BFCL-100 SFT-10.2 61% / SFT-Soup 69%。
- **均衡 general140_v25（610-v3en 的子集）：** reasoning 35（算术 9、应用题 9、逻辑 9、代码 8）、knowledge 25、fmt 20、safety 20、英语 20、翻译 20；base 83/140。详见 [general140_v25 报告](docs/bench/general140-balanced-v25-20261229.md)。
- **旧臂重评：** V21 code/tool 343、V32 340 在 610-v3en rule 上高于 SFT-10.2（334）、低于 SFT-Soup（354）；完整 10 臂表在内部归档。

## 训练

### 预训练与知识 CPT

- **预训练：** 2 × A800 80GB 上共 45.8B token（step 169,500 的 33.33B 快照 + 12.5B 十二月续训：v8h–v8i17 与 fixed6 退火尾），约 21.6k token/s，得到 raw 233k 基座。
- **V19 知识 CPT：** 从 raw 233k 基座续训 +2.5B token（到 step 245,716）：1.664B 新料（reasoning 698.8M、英文 467.8M、过滤后的中文百科 497.4M）+ 0.836B 旧 clean 核心；所有 profile 都少于 1 遍。
- **V19 SFT-2：** 两阶段 SFT（201,257 条通用数据，再 12,977 条官方格式 MCQ）是知识向的 SFT 基线。
- **CPT v3 1.5B pilot（2027-01-01）：** 最终快照 step 238,087（46.81B token）；610-v3 **313/610**（raw base 313）、610-v3en **315/610**（raw base 317）。reasoning +5、fmt +3，safety −3、English −3，knowledge 持平；没有 V19 式塌方。在其上重训 SFT-10.2：610-v3en **339/610**（比 raw SFT-10.2 的 334 高 5），差 1 题未过 340 门禁（step5000 曾到 340）。仍是基座级 pilot，不是发布模型。详见 [CPT v3 报告](docs/bench/cpt-v3-1p5b-20270101/README.md)。

### SFT-10.2 final

- **数据：** 307,680 行 / 248,182 个唯一 prompt / 52.38M token。配比：清洗后的 SFT-10 全量 223,530 行（已含一份 `e_creative` 10,194 行）+ 之前漏收的 E 安全/EQ 数据 24,652 行 ×3 + 再加一份 `e_creative`（10,194 行）= 307,680 行。清除了旧的劣质 safety/empathy 桶、名字/persona 串味，并删掉 2 条已知近似 replay 题。
- **训练：** raw 233k 初始化；6,000 个 packed step，batch 2 × 2048，lr 1e-6，warmup 100，block-diagonal attention mask，no replacement；末 loss 1.9589。
- **没有使用坏答案 SFT、纠错对 SFT 或 DPO。**
- **Checkpoint：** `<CKPT_DIR>/ckpt_sft_v102_full.pt`
- **训练数据：** `<CKPT_DIR>/sft_v20/sft10_2_full_mix_v1.jsonl`

SFT-10.1 是从 SFT-10 step 8000 做的定向修复（62,648 行、2,357 步、lr 3e-7）；step 1200 的 610 达到 331，但更广的评测表现没有恢复，因此未采用。详见 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md)。

内部研究臂（V21–V39 归档）的训练细节在 [内部实验臂日志](docs/bench/internal-arms-log.zh.md)；V41/V44a/V45/V46 见各报告。

## 计算与架构预算

### 参数精确核算

| 组成部分 | 参数量 |
|---|---:|
| Token embedding（65,536 × 2,304） | 150,994,944 |
| 每层 Q/O 投影（2 × 2,304 × 2,304） | 10,616,832 |
| 每层 K/V 投影（2 × 576 × 2,304；4 个 KV 头 × 144） | 2,654,208 |
| 每层 QK-norm（2 × 144） | 288 |
| 每层 SwiGLU gate/up/down（3 × 5,120 × 2,304） | 35,389,440 |
| 每层两个 RMSNorm gain（2 × 2,304） | 4,608 |
| **每层合计** | **48,665,376** |
| 28 个 decoder 层 | 1,362,630,528 |
| 最终 RMSNorm | 2,304 |
| tied LM head | 0（与 embedding 共享） |
| **总计** | **1,513,627,776** |

逐项相加正好等于 README 上报的参数总量，没有未解释的差额。

### Token、时间与硬件

- **Token：** 45.8B（233,078 × 196,608：33.33B + 12.5B 续训；最后约 4.9B 用 fixed6 退火）。按 20×N 经验规则，1.51B 参数对应约 30.3B；45.8B 约为其 1.5 倍，是有意的小模型 over-train，用训练算力换推理成本。
- **吞吐与推算时长：** 按 README 上报的约 21.6k token/s，45.8B token 在纯训练、该平均吞吐下约需 24.5 天；这是由吞吐推算的估算值，不是实测 wall-clock。
- **推算 MFU（估算）：** 按稠密训练常见的 ≈6N FLOPs/token 近似，21.6k token/s 对应约 196 TFLOP/s 的模型算力；按 2 × 312 TFLOP/s 的 bf16 峰值计算约为 31% 的模型 FLOPs 利用率（MFU）。这是由吞吐推算的估算值，不是日志实测指标，且忽略了 attention 等额外 FLOPs。
- **硬件与并行：** 记录中的运行是 2 × A800 80GB。仓库中的预训练入口是双进程 DDP（`torchrun --nproc_per_node=2`），使用 fused AdamW；不是 ZeRO/TP/PP 配置。README 没有记录精确的单卡峰值显存拆分。
- **显存估算：** 1.51B 参数的 bf16 权重 + 梯度约 6.1GB/卡；若 AdamW 动量以 fp32 存储，再加约 12.1GB。精确的优化器状态 dtype 和单卡实测峰值这里没有记录；运行文档为 2 × A800 80GB。
- **Checkpoint：** 预训练 checkpoint 是完整训练状态（模型 + 优化器 + step + tokens-seen）；raw 233k 状态约 16.9GB，因此 CPT 能从 step 245,716 续训。SFT checkpoint 是推理用的 model-only 文件。
- **KV cache（GQA）：** 在 4,096 token、bf16 下，4 个 KV 头的 K/V cache 约 0.25 GiB/序列，16 个 KV 头约 1.0 GiB/序列（不含分配器开销）。
- **架构选择：** QK-norm 对 q/k 做 per-head RMSNorm，是 233k 步长训练的稳定性保险；tied embedding 让输出/输入共享同一张 65,536 × 2,304 矩阵（上表只计一次）；自训 65k BPE 中文优先；没有 chat template，使用 `问：…\n答：`。

### 稳定性与数据纪律

- packed SFT 使用 block-diagonal attention mask 与 no-replacement 采样；QK-norm 开启。
- V19 CPT 所有 profile 都不超过一遍；SFT-10.2 清除了低质量 safety/empathy 桶、名字/persona 串味行和两条已知近似 replay 题。
- 负结果保留在 [内部实验臂日志](docs/bench/internal-arms-log.zh.md)：SFT-10.1 在 step 1200 达到 331/610 但未采用；MLP-only 专家/MoE 线、V35 数学、V36 逻辑 RLVR 都没有带来通用增益。
- 故障域与 NCCL 事件历史保存在归档运行日志中，这里不展开。

### MinHash 去重与 PII

- **MinHash / 近重复：** 语料工具对文档做 token 5-gram 的 MinHash（32 置换、16 band × 2 row）加 LSH 与并查集，产出每个 profile 的 `dedup_keep.npy`；归档的 v21 账本记录 **35/35 个 profile 已处理**，代码、法律等 profile 删除率很高。多个 SFT 构建器和审计也使用 MinHash/LSH 做题面/答案的近似重复检查。覆盖并不统一：部分来源（如 OpenMathReasoning 的 problem 去重）只做精确 hash，残余近重复风险按数据集审计。
- **PII / 密钥：** 文档级清洗会整篇丢弃含手机号、18 位身份证、邮箱、QQ/微信联系方式的文本；agent 日志构建器用正则脱敏 HF/API/GH/AWS/GCP/Slack token、私钥、密码、手机号、身份证和邮箱；RAG 构建器使用同一套人名/金额脱敏规则。审计后，V19 CPT 剔除了含法院文书 PII 的 CWT/法律来源。这些是正则/规则过滤，不是完整的 NER 模型：不能保证 100% 召回，部分网页/法律文本中仍有残余非正式 PII 风险。实现见 [去重工具](ops/corpus/_dedup_profile_gpu.py)、[PII 清洗器](ops/corpus/_clean_bins.py)、[agent 日志脱敏器](ops/corpus/_build_dsh_agent_logs.py) 与 v21 账本。

## 能力与局限

**擅长什么**

- **可复现的 1.5B 基线。** SFT-10.2 final 已发布到 Hugging Face；610-v3en 334（610-v3 历史 333）。项目保留了数据审计、尺子检查与负结果。
- **专家组合。** SFT-Soup（`V38 soup_v28_replace`）由 SFT-10.2 final（0.40）与五个专家（各 0.12：V31 知识、V31 格式、V32 Agent+代码、V33-DPO2、V28 英语）线性合并，没有额外训练；在 610-v3en 主榜规则下 **354/610**（SFT-10.2 334），是当前最好点估计。
- **窄专项确实有增益。** V31 知识 91/112、V31 格式 22/35、V32 code 9/25、V33 翻译 30/37（WMT23 留出集 COMET 0.734 vs base 0.558）、V28 英语探针 44/100，这些都是 slice 增益，不是通用胜利。
- **评测纪律。** 公开只报一套题（610-v3en）和一把规则尺；历史看板与 semantic-only 参考归档/脚注化；负结果保留。

**还不擅长什么**

- **推理与算术。** 均衡 general140_v25 上 base 只有 83/140：reasoning 11/35（算术 3/9、应用题 1/9、逻辑 5/9、代码 2/8）、fmt 11/20。V35 代数/几何因模板重复失败，V36 逻辑 RLVR 因组内零方差停滞。不要把这里的任何 1.5B 臂当作强推理模型。
- **格式/指令遵循。** general140_v25 的 fmt 是 11/20；V31 格式臂只提高到 13/20。
- **专项之间的取舍。** 没有单臂在所有维度都赢；合并模型用部分 agent/英语强度换取了更广的知识、安全和格式收益。
- **全参专家切换。** 逐维/逐题 oracle、任务路由与置信度回退都做过探索，没有取得稳定可部署的净收益；未实现。细节在内部归档。
- **长篇故事、代码执行与产品安全。** 仍然弱；没有红队。研究预览版不是安全评审发布版；服务路径的确定性危机闸门是安全网，不是完整策略。
- **统计强度。** 610 卷的题目抽样区间约 ±19.5 题；140 题子集 ±3–5 题只作方向。这里不做新的显著性宣称。

## 评测

- **唯一公开分数线：610-v3en + `judge_v5.6+patch+key1123b`（规则）。** 610-v3en = 470 core + 均衡 general140_v25 140；6 道印尼语翻译题（supp 2191–2195、2198）换成英语翻译题。610-v3en rule：base 233k **317/610**、SFT-10.2 final **334/610**、SFT-Soup **354/610**（610-v3 历史：313 / 333 / 351）。贪心解码、逐题 `max_tok`；确定性规则判分。
- **Semantic-only 脚注（不是主分）。** 旧榜 hybrid 历史语义口径（规则 v5 通过保留、只对规则失败题用历史 2026-11-26 rubric 重判）在 610-v1 给 **380/367**、610-v3en 给 **376/362**；它没有事实门控，不能和规则分直接比较。610-v1 事实门控 scope A 为 **355/337**。这些只是 semantic-only 参考，不是发布主分。
- **专项评测。** probes_v26（600）、expert suite（76）、WMT23 留出集 + COMET-22、math_extra、logic 300、HardBench 仍用于专项结论；翻译应看 COMET/WMT23，不能只看 610 关键词 translation 维。
- **噪声。** 重测 κ = 0.990（608/610 一致）；题目抽样 95% 区间 ±19.5 题；140 题子集约 ±3–5 题。不做新的显著性宣称。

## 使用

### Hugging Face（SFT-10.2 final）

SFT-10.2 final 权重可作为 Transformers checkpoint 加载：[`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)。权重采用 `Qwen3ForCausalLM` 布局，仓库内提供 `LaniakeaConfig`/`LaniakeaForCausalLM`（`model_type: laniakea`）封装，加载时需传 `trust_remote_code=True`；与源 checkpoint 的 logits 一致性为余弦 0.999833、最大绝对差 0.2923。

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "WILL-GSL/Laniakea-1.5B-from-scratch"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

prompt = "问：中国的首都是哪里？\n答："
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(
        **inputs, max_new_tokens=64, do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
print(tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

使用 `问：…\n答：` 补全格式；没有随附 chat template。

### Hugging Face（SFT-Soup-from-scratch）

额外通用版本见 [`WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)：它由 SFT-10.2 final（0.40）与五个专家（各 0.12）线性权重合并，**没有再做额外训练**。**610-v3en 354/610**（SFT-10.2 334）、**BFCL-400 61.25%**（SFT-10.2 56.25%）；将上面代码的 `repo_id` 换成它即可加载。它是通用补全模型，不是 chat 微调助手；610 agent 规则分低于 SFT-10.2（43 vs 48），尽管 BFCL 提升。从零训练/SFT 经验、评测细节与局限见 [SFT-Soup 发布报告](docs/bench/sft-soup-release-20261230.md) 与 [Hub 模型卡](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch)。

### 自定义 PyTorch checkpoint（其余臂）

其余臂是训练机 `<CKPT_DIR>` 下的内部 checkpoint，未再分发。V37 soup 与 V31–V34 专项臂使用自定义 `.pt` 格式（`model` state_dict + `meta`），由本仓库的 runner 加载；归档的 V22/V23 MoE 实验使用单独的 safetensors 目录。详见 [V37 报告](docs/bench/v37-expert-combination-20261229.md) 与 [内部实验臂日志](docs/bench/internal-arms-log.zh.md)。

```bash
# 仓库冒烟测试
python -m pytest -q
```

历史内部臂的训练命令、checkpoint 路径和评测日志见 [内部实验臂日志](docs/bench/internal-arms-log.zh.md) 与 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md)；当前工作见 [610-v3/general140_v25 报告](docs/bench/general140-balanced-v25-20261229.md) 与 [V37 报告](docs/bench/v37-expert-combination-20261229.md)。checkpoint 和日志仍在训练机上。

## 文档

- [技术报告 — PDF](paper/paper.pdf) · [LaTeX 源](paper/paper.tex)
- [610-v3 / general140_v25 报告](docs/bench/general140-balanced-v25-20261229.md) · [V37 专家组合](docs/bench/v37-expert-combination-20261229.md)
- [V35/V36 数学逻辑](docs/bench/v35-v36-math-logic-20261229.md) · [V33/V34 英语](docs/bench/v33-v34-english-20261229.md)
- [SFT-Soup 发布报告](docs/bench/sft-soup-release-20261230.md) · [V41 专家报告](docs/bench/v41-v27style-experts-20261230.md)
- [V42-GSM 报告](docs/bench/v42-gsm-specialist-20261230.md) · [V43 六专家融合（IF6 负结果）](docs/bench/v43-fusion-six-20261230.md)
- [模型卡（SFT-10.2 final）](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [模型卡（SFT-Soup）](https://huggingface.co/WILL-GSL/Laniakea-1.5B-SFT-Soup-from-scratch) · [部署说明](docs/deploy/k8s.md)

## 仓库结构

```text
ops/train/      预训练与 SFT 训练器、采样器和数据管线
ops/eval/       610 / HardBench / 代码执行评测
ops/bench/      榜单构建、判分器与测试
ops/serve/      OpenAI 兼容适配器和本地聊天页
models/         GPT-500 / 1.5B modern decoder、分页注意力
research/       预训练实验
paper/          paper.tex 与编译后的 PDF
docs/           审计、榜单、模型卡和操作手册
```

## 许可证与致谢

见 [LICENSE](LICENSE)。模型权重和数据产物由本仓库生成；第三方评测模型保留各自许可证。

这是一个人机协作项目：夜神月GSK 定方向与评测标准；DeepSeek Agent 负责训练、评测、数据审计和工程实现。双方共同遵守一条规则：先验证再训练；先对尺子，再信分数。

## 路线图 / 发布清单

- [x] Hugging Face 发布 SFT-10.2 final。
- [x] 额外发布 **SFT-Soup-from-scratch**（`v38_soup_v28_replace`，当前最好通用点估计；[发布报告](docs/bench/sft-soup-release-20261230.md)）。
- [x] 内部研究臂 V21–V46 与均衡 610-v3 评测。
- [x] V38 权重搜索 soup（最佳：soup_v28_replace，610-v3en rule 354）与全参专家切换的离线路由基线（未超过最佳 soup；不部署 MoE 切换）。
- [ ] V38 SFT 臂：格式/指令与均衡通用刷新（见内部队列）。
- [ ] V35 数学数据重建（唯一题、可验证答案）与 V36 逻辑 RLVR 重试，先在数据/方差审计通过后启动。
- [ ] GGUF / 4-bit 量化；公开评测 runner；红队与策略文档；每卡显存/吞吐报告。
- [ ] 打包内部 checkpoint（不在 Hugging Face）。
