"""research/ — 研究级实验骨架（不依赖、不修改 train.py）

模块
----
- ``flops``     参数量（总/非嵌入）与训练算力计量、成本换算
- ``bpb``       bits-per-byte：跨分词器唯一公平的语言建模指标
- ``runner``    单次训练：warmup+cosine、bf16、梯度累积、固定留出集
- ``sweep``     矩阵 × 种子批量运行，JSONL 落盘，可续跑
- ``aggregate`` JSONL → Markdown 表格（mean ± std）

设计约束
--------
1. 所有指标必须可跨分词器比较 → 主指标为 BPB，PPL 仅作参考。
2. 所有随机性必须可复现 → 留出集与评测窗口固定，不随 seed 变化。
3. 抢占式实例会随时被回收 → run_id 幂等，重复运行自动跳过。
"""

__all__ = ["flops", "bpb", "runner"]
