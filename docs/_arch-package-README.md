# 1B 模型架构（给评审看的最小集合）

这一包只有 5 个文件，是「这个模型到底长什么样、怎么训」的全部关键代码。

## 模型本体

| 文件 | 内容 |
|---|---|
| `research/pretrain500.py` | **模型定义**：`RMSNorm` / `Attention`（RoPE + QK-norm + GQA）/ `MLP`（SwiGLU）/ `GPT500` |

配置：`modern=True, tie=True, vocab=65536, d=2048, n_layer=28, n_head=16, n_kv=4, hidden=4608, max_seq=2048`

**参数量 1,220,666,368（1.22B）**，其中 embedding 与输出层共享（tie），词表 65,536。

## 训练

| 文件 | 内容 |
|---|---|
| `config-1_5b.yaml` | 1B 预训练配置（模型 + 训练 + 阶段配比）|
| `ops/train/_train_1b_v2.py` | DDP 训练入口：bf16 autocast + fp32 master、AdamW(fused)、WSD 调度、桶配额采样、断点续训 |
| `ops/corpus/_masked_sampler.py` | 掩码感知采样器：按桶配额抽、按 profile 权重加权、排除验证集 |
| `ops/corpus/_block_sampler.py` | 顺序大块读 + 后台预取（把 IO 与 GPU 计算重叠）|

## 关键数字（都有实测出处）

| 项 | 值 | 出处 |
|---|---|---|
| 参数量 | 1,220,666,368 | `tests/test_config_1b.py` 断言 |
| 双卡吞吐 | 24,156 tok/s | 150 步实测，`docs/_bench-4gpu-vs-2gpu.md` |
| 四卡吞吐 | 37,786 tok/s（仅 1.56×）| 同上；A800 **PCIe 无 NVLink**，通信成瓶颈 |
| 训练总量 | 30B token | `docs/PLAN-30B-20261102.md` |
| 预计工期 | 14.4 天（2 卡）| 30e9 ÷ 24,156 tok/s |
| 学习率 | 3e-4，warmup 2000 | `config-1_5b.yaml` |
| 调度 | WSD（0.75 / 0.93 分段）| 同上；不用 cosine |

## 为什么选现代栈（有对照实验）

同一份数据、同一套训练脚本下，传统栈（LN + GELU + 学习式位置编码）在 500M 规模出现过**训练更久反而退化**的现象；现代栈（RoPE + RMSNorm + SwiGLU + QK-norm）在同期能正常出话。记录见 `docs/`。
