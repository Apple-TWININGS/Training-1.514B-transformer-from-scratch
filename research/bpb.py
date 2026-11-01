"""bits-per-byte（BPB）—— 跨分词器唯一公平的语言建模指标。

为什么不能用 PPL
----------------
困惑度 ``PPL = exp(平均每 token 负对数似然)`` 是 **per-token** 量。词表从 1,899
（字符级）变到 32,000（BPE）时，"一个 token" 对应的文本量完全不同，PPL 的语义随之
改变，**跨分词器直接比较 PPL 是无意义的**。这也是现有 `训练报告.md` 里
`PPL 122.2` 不能进论文的原因。

BPB 把负对数似然归一到 **UTF-8 字节数** 上，与分词粒度解耦：

    BPB = (Σ 负对数似然[nat] / ln 2) / 目标文本的 UTF-8 字节数

常用参考点：均匀分布在 256 个字节上 ≈ 8.0 BPB；英文 SOTA 小模型约 0.6–1.5 BPB。
"""

from __future__ import annotations

import math

LN2 = math.log(2.0)


def bits_per_byte(sum_nll_nats: float, n_bytes: int) -> float:
    """把累计负对数似然（nat）折算为 bits/byte。

    Args:
        sum_nll_nats: 目标 token 的负对数似然之和，单位 nat（不是均值）。
        n_bytes: 这些目标 token 对应的 UTF-8 字节总数（必须 > 0）。
    """
    if n_bytes <= 0:
        raise ValueError("n_bytes must be positive")
    return (sum_nll_nats / LN2) / n_bytes


def mean_nll_per_token(sum_nll_nats: float, n_tokens: int) -> float:
    """平均每 token 负对数似然（nat）。跨分词器不可直接比较。"""
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    return sum_nll_nats / n_tokens


def ppl_from_mean_nll(mean_nll_nats: float) -> float:
    """由平均每 token NLL 得到困惑度。**仅供同分词器内部参考。**"""
    return math.exp(mean_nll_nats)


def byte_lengths_char_vocab(chars: list[str]) -> list[int]:
    """字符词表 → 每个 token id 的 UTF-8 字节长度（BPB 的分母来源）。"""
    return [len(c.encode("utf-8")) for c in chars]
