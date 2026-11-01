"""参数量与算力计量。

论文需要「等算力（equal-FLOPs）」协议与成本列，因此每次 run 都必须自动记录：

- **参数量**：区分「总参数」与「非嵌入参数」。词表大小会直接改变嵌入层参数量，
  不做区分就会在 char vs BPE 的对比里偷偷给大词表更多参数（见 工程路线图.md 2.2）。
- **FLOPs**：``6·N·D`` 为主项，另计注意力的二次项。

FLOPs 估算口径（Kaplan 等常用近似）
-----------------------------------
前向每 token 约 ``2·N + 4·L·T·C``，训练约为前向的 3 倍，故：

    训练 FLOPs ≈ 6·N·D + 12·L·T·C·D

其中 N = 非嵌入参数量，D = 训练 token 数，L = 层数，T = 上下文长度，C = 嵌入维度。
这是一阶近似，不含 LayerNorm / 激活等逐元素开销，用于**相对比较**而非绝对计量。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ParamBreakdown:
    """参数量拆解。"""

    total: int
    embedding: int
    positional: int
    non_embedding: int
    tied: bool

    def as_dict(self) -> dict:
        return asdict(self)


def param_breakdown(model) -> ParamBreakdown:
    """拆解模型的参数量。

    权重绑定时 ``wte.weight is lm_head.weight``，``model.parameters()`` 会自动去重，
    因此 ``total`` 只计一次嵌入；此处据此推导非嵌入参数量。
    """
    wte = model.transformer.wte.weight
    wpe = model.transformer.wpe.weight
    lm_head = model.lm_head.weight

    tied = wte is lm_head
    total = sum(p.numel() for p in model.parameters())
    embedding = wte.numel()
    positional = wpe.numel()

    # 非嵌入 = 总 - 嵌入(含输出头，绑定时已去重) - 位置
    non_embedding = total - embedding - positional
    return ParamBreakdown(
        total=total,
        embedding=embedding,
        positional=positional,
        non_embedding=non_embedding,
        tied=tied,
    )


def train_flops(
    n_non_embedding: int,
    n_tokens: int,
    n_layer: int,
    n_embd: int,
    ctx: int,
    include_attention: bool = True,
    vocab_size: int = 0,
) -> float:
    """训练总算力估算（FLOPs）。

    ⚠️ **``vocab_size`` 不传会显著低估，而且低估量随词表系统性变化。**

    输出投影是 ``d → V`` 的矩阵乘，每 token 前向 ``2Vd``、反向 ``4Vd``（对输入与
    对权重各一次，权重与嵌入层绑定），合计 ``6Vd``。这一项与 ``n_non_embedding``
    **无关**，因此按非嵌入参数算的 ``6ND`` 完全不含它。

    在跨分词器比较里这会直接破坏「等算力」前提。L 档（12 层 / d=768 / ctx=1024）
    实测每 token：

    ============  ========  ==============  =============
    分词器         词表       输出投影/token  实际/token
    ============  ========  ==============  =============
    byte              257          1.2M         624.8M
    bpe-32000      32,000        147.5M         771.0M
    ============  ========  ==============  =============

    差 **23.4%**，且偏差方向固定：**词表越大、拿到的算力越多**，也就是系统性偏袒
    细粒度分词器 —— 而 BPB 排序正是要比较的东西。

    Args:
        vocab_size: 模型侧词表大小（补齐后应传补齐值）。传 0 则不计输出投影，
            仅用于与历史结果对齐；**新代码一律要传**。
    """
    core = 6.0 * n_non_embedding * n_tokens
    attn = 12.0 * n_layer * ctx * n_embd * n_tokens if include_attention else 0.0
    # 输出投影（与嵌入层绑定，只算一次参数但每 token 都要乘）
    head = 6.0 * vocab_size * n_embd * n_tokens if vocab_size else 0.0
    return core + attn + head


def gpu_hours(flops: float, effective_tflops: float) -> float:
    """按有效吞吐（TFLOPS）把 FLOPs 折算成卡时。"""
    if effective_tflops <= 0:
        raise ValueError("effective_tflops must be positive")
    return flops / (effective_tflops * 1e12 * 3600.0)


def cost_cny(gh: float, price_per_gpu_hour: float) -> float:
    """卡时 → 人民币成本。"""
    return gh * price_per_gpu_hour
