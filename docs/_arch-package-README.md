# 1.5B 模型架构（给评审看的最小集合）

这一包只有 5 个文件，是「这个模型到底长什么样、怎么训」的全部关键代码。

## 模型本体

| 文件 | 内容 |
|---|---|
| `research/pretrain500.py` | **模型定义**：`RMSNorm` / `Attention`（RoPE + QK-norm + GQA）/ `MLP`（SwiGLU）/ `GPT500` |

配置：`modern=True, tie=True, vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120, max_seq=4096`

**参数量 1,513,627,776（1.514B）**，其中 embedding 与输出层共享（tie），词表 65,536。
（1.22B / 1.363B 是架构对比时的候选行，**不是当前配置**。）

## 训练

| 文件 | 内容 |
|---|---|
| `config-1_5b.yaml` | 主实验配置（模型 + 训练 + 阶段配比），**结构唯一来源** |
| `ops/train/_train_1b_v2.py` | DDP 训练入口：bf16 autocast + fp32 master、AdamW(fused)、WSD 调度、桶配额采样、断点续训 |
| `ops/corpus/_masked_sampler.py` | 掩码感知采样器：按桶配额抽、按 profile 权重加权、排除验证集 |
| `ops/corpus/_block_sampler.py` | 顺序大块读 + 后台预取（把 IO 与 GPU 计算重叠）|

## 关键数字（都有实测出处）

| 项 | 值 | 出处 |
|---|---|---|
| 参数量 | **1,513,627,776** | `tests/test_config_1b.py` 现算断言 |
| 训练总量 | **31B token**（步数 **1,261,393**；v2.0 续训 +15B）| `config-1_5b.yaml` `train.tokens` |
| micro × seq | **3 × 4096**（每卡 12,288 / 全局 24,576 token/步）| 同上；与旧 6×2048 乘积相同 |
| 显存/卡 | **67.7 GB**（seq4096×micro3 与 seq2048×micro6 相同，实测）| `docs/事实基线与口径.md` §0.3 |
| 单卡吞吐 | 14,525 tok/s（实测）| 同上 |
| 双卡吞吐 | **17,229 tok/s（实测，200 步仍在爬坡）** | 同上 |
| 双卡吞吐 | **20,548 tok/s（实测，800 步稳态）** | `docs/事实基线与口径.md` §0.3 |
| 工期 | **17.5 天（2 卡，基于 20,548 实测）；+15B 续训 ≈8.5 天** | 同上 |
| 学习率 | 3e-4，warmup 2000 | `config-1_5b.yaml` |
| 调度 | WSD（0.75 / 0.93 分段）| 同上；不用 cosine |

> 四卡 37,786 tok/s（仅 1.56×）是 **1.22B 架构下**的历史实测，现行 1.514B 架构未重测；
> A800 **PCIe 无 NVLink**、通信成瓶颈这一结论不变（`docs/_bench-4gpu-vs-2gpu.md`）。

## 为什么选现代栈（有对照实验）

同一份数据、同一套训练脚本下，传统栈（LN + GELU + 学习式位置编码）在 500M 规模出现过**训练更久反而退化**的现象；现代栈（RoPE + RMSNorm + SwiGLU + QK-norm）在同期能正常出话。记录见 `docs/`。
