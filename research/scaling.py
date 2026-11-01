"""``research/scaling.py`` —— 任意规模档的算力 / 语料 / 显存核算。

与 ``research/scales.py`` 的分工
--------------------------------
``scales.py`` 是**当前计划**（S/M/L/XL/1B）的唯一真源：超参写死在那里。
本模块回答的是「**如果换个规模会怎样**」—— 尤其是远超 L 的那些档。
两者共用 ``models.gpt`` / ``research.flops`` / ``research.scales``，不重复实现。

它刻意把**三件容易被分开讨论的事放在一起算**，因为它们必须一起看：

1. **算力与钱**：FLOPs → 卡时 → ¥。
2. **语料够不够**：token 预算 ÷ 语料实际 token 数 = 需要重复多少遍。
3. **装不装得下**：参数+梯度+优化器状态 与 激活、logits。

只看第 1 项会得出「加钱就能做」的结论，而真正杀死计划的是第 2 项 ——
语料不够时，模型不是在学语言，是在背语料；而在**分词器对比**里这尤其致命，
因为不同分词器的重复程度不同，背诵量就不同，于是「分词粒度」这个自变量被
「见过多少遍」污染。那正是本研究整套等算力协议要排除的东西。

用法::

    python -m research.scaling --tier L --tier XL --preset 7b
    python -m research.scaling --preset 7b --corpus-tokens 826310873,205999517 \\
        --corpus-chars 330001322
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch

from models.gpt import GPT, GPTConfig
from research.flops import cost_cny, gpu_hours, param_breakdown, train_flops
from research.scales import TOKENS_PER_PARAM, training_memory
from console_utf8 import enable_utf8_output

__all__ = ["PRESETS", "ScalingRow", "analyse", "format_report"]

# 单卡有效吞吐假设（A800 bf16 峰值 156 TFLOPS）。规律：模型越大 MFU 越高，
# 但**超过某个规模后不再上升** —— 大模型的瓶颈从 kernel 效率转向通信与调度。
# 这些是假设值，不是实测；上机后应回填实测 tok/s。
TFLOPS = {"S": 30.0, "M": 45.0, "L": 55.0, "XL": 75.0, "1B": 90.0, "7B": 110.0}

# (n_layer, n_head, n_embd, block_size) —— 与本项目 SCALES 同构的 dense decoder-only。
# XL / 1B 与 research/scales.py 保持一致；再往上是对照用的常见公开配置。
PRESETS: dict[str, tuple[int, int, int, int]] = {
    "S": (6, 6, 384, 512),
    "M": (12, 8, 512, 1024),
    "L": (12, 12, 768, 1024),
    "XL": (24, 16, 1024, 1024),
    "1B": (36, 16, 1536, 1024),
    # 以下是**开源发布**量级的对照档，与本项目的实验档不是一回事：
    # 2B / 3B 用的是当前开放模型常见的长上下文配置（ctx 4096）。
    "2b": (28, 16, 2560, 4096),
    "3b": (28, 24, 3072, 4096),
    "7b": (32, 32, 4096, 4096),      # LLaMA-7B 量级：12·32·4096² ≈ 6.4B 非嵌入
    "13b": (40, 40, 5120, 4096),     # LLaMA-13B 量级
}

# 惯例上限：同一份数据重复超过约 10 遍就开始变成记忆而非泛化。
EPOCH_LIMIT = 10


@dataclass
class ScalingRow:
    tier: str
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    non_embedding: int
    total: int
    tokens: int
    flops: float
    gpu_hours: float
    cost_cny: float
    tflops: float
    # 按「每个分词器各自的语料 token 数」算出的 epoch 数
    epochs: dict[str, float]
    mem: object


def analyse(
    tier: str,
    *,
    vocab_size: int = 32000,
    tokens_budget: int | None = None,
    n_runs: int = 18,
    price_per_gpu_hour: float = 8.0,
    corpus_tokens: dict[str, int] | None = None,
    batch: int | None = None,
    spec: tuple[int, int, int, int] | None = None,
) -> ScalingRow:
    """核算单个规模档。

    Args:
        tier: 档名（用于显示与吞吐查表）。
        tokens_budget: 训练 token 数；``None`` = Chinchilla 20 token/参数。
        n_runs: 跑多少个 run（本项目是 6 分词器 × 3 seed = 18）。
        corpus_tokens: ``{分词器名: 语料里的 token 数}``，用于算 epoch。
        batch: 显存估算用的 batch；``None`` 时按规模自动取（大模型自动减小）。
        spec: 覆盖 ``PRESETS[tier]`` 的 ``(n_layer, n_head, n_embd, block_size)``。
    """
    n_layer, n_head, n_embd, block_size = spec or PRESETS[tier]
    # ⚠️ 在 **meta 设备**上建模型，只为数参数。
    #
    # 这里要的只是几个整数，但按真实配置实例化会真分配权重：7B 档的
    # 32 层 × 4096 维就是 64 亿参数（fp32 约 26 GB、耗时约 90 秒），
    # 一个算账工具为此吃掉 26 GB 内存是不可接受的。
    # meta 张量不分配存储，`numel()` 照常工作 —— 实测同一配置从 90 秒降到 3.7 秒，
    # 且参数量与真实实例化**逐位相同**。
    with torch.device("meta"):
        probe = GPT(GPTConfig(vocab_size=1, n_layer=n_layer, n_head=n_head,
                              n_embd=n_embd, block_size=block_size, dropout=0.0))
    pb = param_breakdown(probe)
    positional = pb.positional
    non_embedding = pb.total - pb.embedding - pb.positional
    embedding = vocab_size * n_embd
    total = non_embedding + positional + embedding

    # 与 research/scales.py 的 report() 用同一套口径，保证两处参数一致。

    tokens = int(tokens_budget if tokens_budget is not None
                 else total * TOKENS_PER_PARAM)
    tf = TFLOPS.get(tier, 110.0)
    # ⚠️ 必须传 vocab_size：输出投影是 d→V 的矩阵乘，每 token 6·V·d，
    #    与 nn.Embedding 参数无关，因此按非嵌入参数算的 6ND 不含它。
    #    漏掉它会让**大词表分词器**的算力被系统性低估（L 档 V=32000 时约 23%），
    #    在跨分词器比较里等于偷偷给细粒度分词器更多算力。
    fl = train_flops(non_embedding, tokens, n_layer, n_embd, block_size,
                     vocab_size=vocab_size)
    gh = gpu_hours(fl, tf)

    if batch is None:
        # 大模型要用小 batch：激活与 logits 都与 batch 成正比
        batch = 32 if total < 2e9 else (8 if total < 8e9 else 4)

    mem = training_memory(total, vocab_size, batch, block_size, n_layer, n_embd)
    epochs = {k: tokens / v for k, v in (corpus_tokens or {}).items()}

    return ScalingRow(
        tier=tier, n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
        non_embedding=non_embedding, total=total, tokens=tokens, flops=fl,
        gpu_hours=gh, cost_cny=cost_cny(gh * n_runs, price_per_gpu_hour), tflops=tf,
        epochs=epochs, mem=mem,
    )


def _wall(hours: float) -> str:
    if hours < 48:
        return f"{hours:,.0f} 小时"
    if hours < 24 * 900:
        return f"{hours / 24:,.1f} 天"
    return f"{hours / 24 / 365:,.1f} 年"


def format_report(rows: list[ScalingRow], *, n_runs: int,
                  price: float, cards: tuple[int, ...] = (1, 8, 64)) -> str:
    out: list[str] = []
    out.append(f"算力与成本（Chinchilla {TOKENS_PER_PARAM} token/参数；"
               f"{n_runs} run；¥{price:.0f}/卡时）")
    out.append("")
    head = (f"| 档 | 层 | 维度 | ctx | 非嵌入参数 | 总参数 | token 预算 | "
            f"卡时/run | {n_runs} run 卡时 | **总费用** |")
    out.append(head)
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        out.append(
            f"| {r.tier} | {r.n_layer} | {r.n_embd} | {r.block_size} | "
            f"{r.non_embedding:,} | {r.total:,} | {r.tokens:,} | "
            f"{r.gpu_hours:,.0f} | {r.gpu_hours * n_runs:,.0f} | "
            f"**¥{r.cost_cny:,.0f}** |"
        )

    out += ["", "墙钟（总卡时不变，只改变等待时间）", ""]
    out.append("| 档 | " + " | ".join(f"{c} 卡" for c in cards) + " |")
    out.append("|---|" + "---:|" * len(cards))
    for r in rows:
        cells = " | ".join(_wall(r.gpu_hours * n_runs / c) for c in cards)
        out.append(f"| {r.tier} | {cells} |")

    if any(r.epochs for r in rows):
        out += ["", f"语料够不够（= 需要把语料重复多少遍；惯例上限约 {EPOCH_LIMIT} 遍）", ""]
        names = list(rows[0].epochs)
        out.append("| 档 | " + " | ".join(names) + " | 判定 |")
        out.append("|---|" + "---:|" * len(names) + "---|")
        for r in rows:
            worst = max(r.epochs.values())
            verdict = "✅ 可接受" if worst <= EPOCH_LIMIT else (
                "⚠️ 偏多" if worst <= 3 * EPOCH_LIMIT else "⛔ 变成了背诵")
            cells = " | ".join(f"{r.epochs[n]:,.0f}×" for n in names)
            out.append(f"| {r.tier} | {cells} | {verdict} |")

    out += ["", "单卡显存（bf16 参数+梯度 + Adam fp32 m/v + fp32 master ≈ 16 B/参数）", ""]
    out.append("| 档 | 参数相关 | 逐层激活 | logits | 合计 | A800 80GB |")
    out.append("|---|---:|---:|---:|---:|---|")
    for r in rows:
        m = r.mem
        verdict = "✅ 装得下" if m.total_gib < 70 else (
            "⚠️ 需多卡切分" if m.total_gib < 160 else "⛔ 单卡完全不可能")
        out.append(f"| {r.tier} | {m.params_gib:,.1f} GB | {m.activations_gib:,.1f} GB | "
                   f"{m.logits_gib:,.1f} GB | **{m.total_gib:,.1f} GB** | {verdict} |")

    return "\n".join(out)


def main() -> None:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="任意规模档的算力/语料/显存核算")
    ap.add_argument("--tier", action="append", default=[],
                    help=f"档名，可重复；可选 {', '.join(PRESETS)}")
    ap.add_argument("--preset", action="append", default=[],
                    help="同 --tier，便于直接写 --preset 7b")
    ap.add_argument("--n-runs", type=int, default=18, help="run 数（默认 6 分词器 × 3 seed）")
    ap.add_argument("--price", type=float, default=8.0, help="¥/卡时")
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--tokens-budget", type=float, default=None,
                    help="覆盖训练 token 数（默认 Chinchilla 20/参数）。"
                         "用于算「对齐某个开源模型的训练量」要多少钱，"
                         "例如 Qwen2.5 系列用了最多 18T token。")
    ap.add_argument("--corpus-tokens", default=None,
                    help="逗号分隔的语料 token 数（每个分词器一个），用于算 epoch")
    ap.add_argument("--corpus-names", default=None,
                    help="与 --corpus-tokens 对应的名字，逗号分隔")
    ap.add_argument("--cards", default="1,8,64", help="墙钟表要列出的卡数")
    args = ap.parse_args()

    tiers = args.tier + args.preset or ["L", "XL", "1B", "7b"]
    corpus_tokens = None
    if args.corpus_tokens:
        vals = [int(x) for x in args.corpus_tokens.split(",") if x.strip()]
        names = (args.corpus_names.split(",") if args.corpus_names
                 else [f"tok{i}" for i in range(len(vals))])
        if len(names) != len(vals):
            ap.error("--corpus-names 与 --corpus-tokens 数量必须一致")
        corpus_tokens = dict(zip(names, vals))

    rows = [analyse(t, vocab_size=args.vocab, n_runs=args.n_runs,
                    price_per_gpu_hour=args.price, corpus_tokens=corpus_tokens,
                    tokens_budget=int(args.tokens_budget) if args.tokens_budget else None)
            for t in tiers]
    print(format_report(rows, n_runs=args.n_runs, price=args.price,
                        cards=tuple(int(c) for c in args.cards.split(","))))


if __name__ == "__main__":
    main()
