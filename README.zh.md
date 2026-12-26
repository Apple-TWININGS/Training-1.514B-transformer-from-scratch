# Laniakea-1.5B

**在 2 × A800 上从零训练的 1.51B 参数 decoder-only 语言模型：45.8B token、中文优先、自训 65k tokenizer、尺子经审计的评测体系。**

![Params](https://img.shields.io/badge/Params-1.51B-blue)
![Tokens](https://img.shields.io/badge/Pretraining-45.8B_tokens-blue)
![Context](https://img.shields.io/badge/Context-4096-9cf)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Research_Preview-orange)

[Hugging Face 权重](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [English README](README.md) · [技术报告（PDF）](paper/paper.pdf) · [最新 SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) · [模型卡](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)

Laniakea-1.5B 是一个关于「小模型从零训练到底能走多远」的研究项目：自训 tokenizer、45.8B token 预训练、逐桶审计的数据管线，以及一套在相信分数之前先检查尺子的评测体系。它不是对 Qwen、Llama 或任何外部基座的包装，权重从随机初始化开始训练。

> **状态：** 研究预览版。**SFT-10.2 final** 已发布到 Hugging Face：[`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) —— 原生 `Qwen3ForCausalLM` 兼容 safetensors，可直接用 `AutoModelForCausalLM` 加载，无需 `trust_remote_code`。项目里另有多个面向不同目标的实验臂（自定义 PyTorch checkpoint，位于训练机、未再分发）；按任务选择版本。

## 一览

| 项 | 值 |
|---|---|
| **参数量** | 1,513,627,776 |
| **架构** | Decoder-only Transformer：`d_model=2304`、28 层、16 个注意力头、4 个 KV 头（GQA）、SwiGLU 5120、RoPE、QK-norm、RMSNorm、tied embedding |
| **上下文** | 4,096 token |
| **Tokenizer** | 自训 BPE，65,536 词表 |
| **预训练** | 2 × A800 80GB 上训练 45.8B token（41.5B 主训练 + 4.3B 退火），约 21.6k tok/s；raw 233k 基座 |
| **知识 CPT** | V19：从 raw 233k 基座续训 +2.5B token，到 step 245,716 |
| **最新 SFT** | SFT-10.2 final：raw 233k 基座 + 307,680 行数据，6,000 个 packed step |
| **语言** | 中文优先，兼顾英文；评测和 SFT 数据中包含少量多语言材料 |
| **发布** | SFT-10.2 final 已发布到 [Hugging Face](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)（`model.safetensors` + Qwen3 兼容 config/tokenizer，MIT）；其余臂为训练机上的自定义 `.pt` checkpoint（未再分发） |

## 模型家族：该选哪个 checkpoint？

| 臂 | 适合什么 | 代表结果 |
|---|---|---|
| **SFT-10.2 final** | 当前 **610 规则分**候选；综合 agent / reasoning 侧 | **610 规则：334 / 610（54.8%）** |
| **V5 clean** | 短答/合规参考；旧语义分以及 creative/code 基线 | 610 规则 **330** / 旧语义 **361**；pilot-50 **24/50** |
| **V19 SFT-2** | 知识 CPT 后的 SFT 基线 | 610 规则：**311 / 610** |
| **V11 HardBench** | 代码/工具调用实验 | HardBench v1 **37/90**；610 规则 317 / 旧语义 348 |
| **V7d** | 实验性故事臂 | 故事 judge **1.20/5**（故事臂中最好，但仍偏弱） |

这些臂的训练目标不同，不能拼成同一个榜单。**尤其注意：V5 clean 的旧语义 361 和 SFT-10.2 的规则 334 使用的是不同尺子，不能直接相减；上表每一对规则/语义数字同理。**

目前只有 **SFT-10.2 final** 打包发布到 Hugging Face。其余臂是训练机上的自定义 PyTorch checkpoint（`model` state_dict + `meta`，未再分发），由本仓库的 runner 加载。

## 最新结果：SFT-10

| 模型 | 610（`judge_v5`） |
|---|---:|
| V5 clean | 330 |
| SFT-10 final | 327 |
| SFT-10.1 best（step 1200） | 331 |
| SFT-10.2 step 1000 | 326 |
| **SFT-10.2 final（step 6000）** | **334** |

SFT-10.2 final 是同口径 610 的新点估计：比 V5 clean **+4 题**。610 的配对结果是 SFT 独对 54 / V5 独对 50，exact McNemar **p = 0.769**——这是一个新的最高点估计，不是统计上稳赢，也不是全维提升。

相对 V5 clean，SFT-10.2 final 主要赢在 **agent（+7）**、**reasoning（+3）**、**translation（+2）**；主要输在 **creative（−5）**、**code（−2）**、**safety（−2）**、**knowledge（−2）**。因此两个模型的适用场景不同：

- **SFT-10.2 final**：当前 610 规则分候选，偏 agent、推理和翻译。
- **V5 clean**：更好的短答/合规与创作基线；creative 仍以 18/30 对 13/30 领先，也保留了旧的语义分。

外部评测和快速评测子集这里不重复展开；当前结果和局限都在 [技术报告](paper/paper.pdf) 与 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) 中。

## 训练

### 预训练与知识 CPT

- **预训练：** 2 × A800 80GB 上共 45.8B token（41.5B 主训练 + 4.3B 退火），约 21.6k token/s，得到 raw 233k 基座。
- **V19 知识 CPT：** 从 raw 233k 基座续训 +2.5B token（到 step 245,716）：1.664B 新料（reasoning 698.8M、英文 467.8M、过滤后的中文百科 497.4M）+ 0.836B 旧 clean 核心；所有 profile 都少于 1 遍。
- **V19 SFT-2：** 两阶段 SFT（201,257 条通用数据，再 12,977 条官方格式 MCQ）是知识向的 SFT 基线。外部评测仍是已记录的弱项，不作为这里的宣传指标。

### SFT-10.2 final

- **数据：** 307,680 行 / 248,182 个唯一 prompt / 52.38M token。配比：清洗后的 SFT-10 全量 223,530 行（已含一份 `e_creative` 10,194 行）+ 之前漏收的 E 安全/EQ 数据 24,652 行 ×3 + 再加一份 `e_creative`（10,194 行）= 307,680 行。清除了旧的劣质 safety/empathy 桶、名字/persona 串味，并删掉 2 条已知近似 replay 题。
- **训练：** raw 233k 初始化；6,000 个 packed step，batch 2 × 2048，lr 1e-6，warmup 100，block-diagonal attention mask，no replacement；末 loss 1.9589。
- **没有使用坏答案 SFT、纠错对 SFT 或 DPO。**
- **Checkpoint：** `<CKPT_DIR>/ckpt_sft_v102_full.pt`
- **训练数据：** `<CKPT_DIR>/sft_v20/sft10_2_full_mix_v1.jsonl`

SFT-10.1 是从 SFT-10 step 8000 做的定向修复（62,648 行、2,357 步、lr 3e-7）；step 1200 的 610 达到 331，但更广的评测表现没有恢复，因此未采用。详见 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md)。

## 能力与局限

**相对擅长**

- 1.5B 规模下的中文知识、推理和指令遵循任务。
- SFT-10.2 是家族里最新的 610 规则分最高点；相对增益集中在 agent、reasoning、translation。
- V5 clean 是短答/合规参考；V11 HardBench 是代码/工具专项臂。

**还不够好**

- **创作与写故事。** V5 clean 在 610 creative 上以 18/30 对 13/30 领先 SFT-10.2；但这 18/30 里也有短碎、退化的答案。故事臂 V7d 也只有 1.20/5；SFT-10.2 和 V5 clean 都不是可靠的故事模型，容易超长、复读、缺反转或跑题。
- **强推理和算术偏弱。** 外部评测在家族里整体仍弱，不在这里当作能力宣传；完整数字和口径见 [技术报告](paper/paper.pdf)。
- **代码与严格指令遵循。** V5 clean 的 610 code 为 4/25，SFT-10.2 为 2/25；要做代码/工具实验应从专门的 V11 HardBench 臂开始。
- **统计确定性。** 610 比 V5 clean 高的 4 题在噪声内（p=0.769），同时 creative、code 更低。
- **产品安全。** 还没有红队；Hugging Face 导出是研究预览 checkpoint，不是经过安全评审的发布版。服务路径有确定性的前置危机闸门，但那是安全网，不是完整策略。高风险法律、医疗、金融建议必须人工复核。

## 评测

- **610 clean**：内部 12 维回归榜。当前主口径是确定性的 `judge_v5` 规则分；旧语义分单独报告。当前规则最高为 **SFT-10.2 final 334/610**；V5 clean 为规则 330 / 语义 361。
- **Pilot-50**：知识、推理、安全、写作、产品五类 ×10 题；确定性判据 + rubric。V5 clean 24/50，V11 27/50，V7d 23/50。
- **尺子噪声**：重测一致性 Cohen's κ = 0.990（608/610 一致，±2 题）；题目抽样 95% 区间 ±19.5 题（±3.2 个百分点）。judge 版本不可互换，分数只能在同一冻结尺子内比较。
- **外部评测和快速子集**：CMMLU、GSM8K 等外部评测的记录在 [技术报告](paper/paper.pdf) 中。它们目前还不具竞争力，因此 README 仍以内部 610 榜作为主要回归信号，不把这些成绩当成卖点。

我们报告负结果和不显著的增益。[技术报告](paper/paper.pdf)、[SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) 中有尺子、配对检验、数据审计和负结果的详细记录。

## 使用

### Hugging Face（SFT-10.2 final）

SFT-10.2 final 权重可作为标准 Transformers checkpoint 加载：[`WILL-GSL/Laniakea-1.5B-from-scratch`](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)。导出使用原生 `Qwen3ForCausalLM` 架构，无需 `trust_remote_code`；与源 checkpoint 的 logits 一致性为余弦 0.999833、最大绝对差 0.2923。

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "WILL-GSL/Laniakea-1.5B-from-scratch"
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModelForCausalLM.from_pretrained(
    repo_id, torch_dtype=torch.bfloat16, device_map="auto"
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

### 自定义 PyTorch checkpoint（其余臂）

其余臂（V5 clean、V19 SFT-2、V11 HardBench、V7d）是训练机 `<CKPT_DIR>` 下的自定义 PyTorch checkpoint（`model` state_dict + `meta`），由仓库自带的 runner 加载，不能直接 `AutoModel.from_pretrained`。

```bash
# 仓库冒烟测试
python -m pytest -q
```

具体训练命令、checkpoint 路径和评测日志见 [SFT-10 审计](docs/audit/sft10-1-sft10-2-20261225.md) 与 [技术报告](paper/paper.pdf)；checkpoint 和日志不在 git 中，仍保存在训练机上。

## 文档

- [技术报告 — PDF](paper/paper.pdf) · [LaTeX 源码](paper/paper.tex)
- [最新 SFT-10.1/10.2 审计](docs/audit/sft10-1-sft10-2-20261225.md)
- [V19 knowledge-CPT / SFT 记录](docs/sft/sft-v19-cmmlu-20261223.md)
- [V5 clean 榜单](docs/bench/board610_v5clean_20261217.md) · [V11 HardBench](docs/bench/v11-hardbench-20261217.md) · [Pilot-50](docs/bench/smallmodel-pilot-v1/README.md)
- [模型卡](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch) · [部署说明](docs/deploy/k8s.md)
- [英文 README](README.md) · [归档 README](docs/_archive-README-20261221.md)（旧版完整运行日志）

## 仓库结构

```text
ops/train/      预训练与 SFT 训练器、采样器和数据管线
ops/eval/       610 / HardBench / CMMLU / 代码执行评测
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

- [x] Hugging Face safetensors + `config.json` + tokenizer 文件（SFT-10.2 final，[WILL-GSL/Laniakea-1.5B-from-scratch](https://huggingface.co/WILL-GSL/Laniakea-1.5B-from-scratch)）
- [ ] GGUF / 4-bit 量化（面向已发布的 SFT-10.2 导出；11 月臂已有 q4_k_m 测试，见技术报告）
- [ ] 可复现 610 / 外部评测的公开评测 runner
- [ ] 红队测试与安全策略文档
- [ ] same-`b2` 重启对照与 seed 研究（技术报告中尚未完成的项目）
- [ ] 打包其余臂（V5 clean、V11、V7d、V19）
