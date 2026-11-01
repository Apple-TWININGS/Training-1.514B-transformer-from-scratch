"""``research/scales.py`` —— 规模档 S/M/L 的**唯一**定义，以及参数量 / 显存 / 算力核算。

论文里的「3 个规模点」就是这三档。任何地方需要规模配置都从这里取，不要在别处复制
超参数 —— 两处各有一份配置就是漂移与复现性事故的来源。

直接运行可打印核算表::

    python -m research.scales
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from models.gpt import GPT, GPTConfig
from research.flops import cost_cny, gpu_hours, param_breakdown, train_flops
from console_utf8 import enable_utf8_output

# ---------------------------------------------------------------------------
# 三档规模（非嵌入参数量约为 10M / 38M / 86M）
#
# ⚠️ 不要盲目加大。论文的主张是「等算力下的相对排序」，不是绝对性能；
#    超过 L 档只增加成本，不增加任何论文需要的证据。
# ---------------------------------------------------------------------------
SCALES: dict[str, dict] = {
    "S": {"n_layer": 6, "n_head": 6, "n_embd": 384, "block_size": 512},
    "M": {"n_layer": 12, "n_head": 8, "n_embd": 512, "block_size": 1024},
    "L": {"n_layer": 12, "n_head": 12, "n_embd": 768, "block_size": 1024},
    # 以下两档是「加一个规模点」的候选，不是当前计划的一部分。
    # 动机只有一个：应对「你的结论在更大规模上还成立吗」这一审稿问题。
    "XL": {"n_layer": 24, "n_head": 16, "n_embd": 1024, "block_size": 1024},
    "1B": {"n_layer": 36, "n_head": 16, "n_embd": 1536, "block_size": 1024},
}

# A800 有效吞吐（**实测**，2026-10-01，AutoDL A800 80GB PCIe，torch 2.11.0+cu128）。
#
# 来历（每一档都要说得出出处，否则又变回拍脑袋）：
#
#   S = **18 个真实 run 反推**，最可信的一档：
#       python -m research.calibrate --from-results research/results/pilot-s.jsonl --tier S
#       2,949,120,000 token / 5,950 s = 495,661 tok/s
#       × 151.8 MFLOPs/token = **75.2 TFLOPS**
#       真实规模、真实步数、含评测开销 —— 也就是实际按小时付费的那部分。
#
#   L = 60 步长跑实测（`python -m research.calibrate --tier L`）→ **131.8 TFLOPS**。
#       步数偏少属**乐观**估计；不过它有个独立旁证：用 S 的实测比值外推得到 137.9，
#       两者相差 4.6%，互相印证。
#
#   M = **推断，尚未实测**：按 S 与 L 两个实测比值的几何平均缩放假设值
#       √(2.51 × 2.40) = 2.46 → 45 × 2.46 ≈ **110**。跑完 pilot-m 应当替换成实测。
#
#   XL / 1B = 仍为**假设**（按同一比例外推，无任何实测支撑）。
#
# ⚠️ 原假设值（30/45/55）系统性偏保守 **2.4–2.5 倍** —— 也就是说文档里的成本表
#    曾按同样的倍数**高估**花费（pilot-l「140 卡时 / ¥1,121」实际约 58 卡时）。
#    规律仍然成立：模型越大 MFU 越高（算术强度上升、kernel 更容易打满）。
ASSUMED_TFLOPS = {"S": 75.2, "M": 110.0, "L": 132.0, "XL": 180.0, "1B": 216.0}

# 完整做一遍的 run 数（6 分词器 × 3 seed），用于估算总预算
TOKENIZERS = 6
SEEDS = 3

# 研究用的分词器词表大小（见 docs/research-plan.md 4.2）
VOCABS = {"char": 6000, "bpe-4k": 4000, "bpe-8k": 8000, "bpe-16k": 16000, "bpe-32k": 32000, "byte": 256}

# Chinchilla 最优：每参数 20 个 token
TOKENS_PER_PARAM = 20


@dataclass
class ScaleReport:
    name: str
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    non_embedding: int
    positional: int

    def embedding(self, vocab_size: int) -> int:
        return vocab_size * self.n_embd

    def total(self, vocab_size: int) -> int:
        return self.non_embedding + self.positional + self.embedding(vocab_size)


def build(name: str, vocab_size: int) -> GPT:
    """按档名构建模型（用于精确统计参数量）。"""
    spec = SCALES[name]
    return GPT(
        GPTConfig(
            vocab_size=vocab_size,
            n_layer=spec["n_layer"],
            n_head=spec["n_head"],
            n_embd=spec["n_embd"],
            block_size=spec["block_size"],
            dropout=0.0,
        )
    )


def report(name: str) -> ScaleReport:
    """实测某一档的参数量（含位置嵌入，嵌入层按 vocab=1 归一后单独算）。"""
    from research.flops import param_breakdown

    model = build(name, vocab_size=1)  # 嵌入层置 1，便于分离出非嵌入部分
    pb = param_breakdown(model)
    spec = SCALES[name]
    return ScaleReport(
        name=name,
        n_layer=spec["n_layer"],
        n_head=spec["n_head"],
        n_embd=spec["n_embd"],
        block_size=spec["block_size"],
        # vocab=1 时 total 里含 1×n_embd 的嵌入，扣掉
        non_embedding=pb.total - pb.positional - pb.embedding,
        positional=pb.positional,
    )


@dataclass
class MemoryReport:
    """训练显存分项估算（GiB）。"""

    params_gib: float
    activations_gib: float
    logits_gib: float
    total_gib: float

    @property
    def dominant(self) -> str:
        parts = {"参数+梯度+优化器": self.params_gib, "逐层激活": self.activations_gib,
                 "logits 相关": self.logits_gib}
        return max(parts, key=parts.get)


def training_memory(
    n_params: int,
    vocab_size: int,
    batch: int,
    ctx: int,
    n_layer: int,
    n_embd: int,
    *,
    bytes_per_param: int = 16,
    fused_ce: bool = False,
) -> MemoryReport:
    """训练显存估算（GiB），**分项列出**，用于判断"单卡装不装得下"。

    ⚠️ 早先版本的公式是 ``batch*ctx*n_embd*n_layer*4``，它**漏掉了最大的一块
    —— logits**，把 L 档估成 2.77 GB（实际约 20 GB，低约 8 倍）。按那个数字去选
    24 GB 卡就会 OOM。所以这里改成按来源分项算，并把 logits 单列出来。

    三项来源：

    1. **参数相关**：bf16 参数(2) + bf16 梯度(2) + Adam m/v fp32(8) + fp32 master(4)
       ≈ 16 B/参数。
    2. **逐层激活**（bf16，不做梯度检查点时全部保留到反传）：
       每层约 ``4`` 个 ``b·s·d`` 张量（两个 LayerNorm 输出、attention 输出、
       attention 投影输出）+ ``2`` 个 ``b·s·4d`` 张量（MLP 中间与 GELU 输出）。
       用 SDPA 后不再物化 ``(B,H,T,T)``，所以这里没有二次项 —— 这正是 P1-1 的收益。
    3. **logits**：``b·s·V`` 个元素。这一项随**词表**线性增长，是分词器比较里
       最容易被忽略的一项 —— 32k 词表比 4k 词表在这一项上贵 8 倍。
       默认按 bf16 前向 + fp32 的 cross_entropy 上采样 + fp32 反向梯度
       共约 10 B/元素计。若用 fused/chunked cross-entropy（``fused_ce=True``），
       上采样与梯度都不需完整物化，按 2 B/元素计。

    Args:
        fused_ce: 是否使用融合 / 分块的 cross-entropy。默认 ``False`` —— 本项目
            当前用的是朴素 ``F.cross_entropy(logits.reshape(-1, V), ...)``，
            按它算才符合实际。
    """
    param_bytes = n_params * bytes_per_param
    act_per_layer = batch * ctx * n_embd * 4 * 2 + batch * ctx * 4 * n_embd * 2 * 2
    act_bytes = act_per_layer * n_layer
    per_logit = 2 if fused_ce else 10
    logits_bytes = batch * ctx * vocab_size * per_logit
    total = param_bytes + act_bytes + logits_bytes
    gib = 1024**3
    return MemoryReport(
        params_gib=param_bytes / gib,
        activations_gib=act_bytes / gib,
        logits_gib=logits_bytes / gib,
        total_gib=total / gib,
    )


def main() -> None:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="规模档参数量 / 算力 / 显存 / 成本核算")
    ap.add_argument("--vocab", type=int, default=32000, help="嵌入层词表大小（默认 32k）")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--price-per-gpu-hour", type=float, default=8.0, help="A800 约 ¥8/卡时")
    ap.add_argument("--tflops", type=float, default=55.0,
                    help="有效吞吐 TFLOPS（A800 bf16，MFU 约 35%%）")
    args = ap.parse_args()

    print("=" * 88)
    print(f"规模档核算（嵌入词表 = {args.vocab:,}，batch = {args.batch}）")
    print("=" * 88)
    print(f"{'档':<3}{'层':>4}{'头':>4}{'维度':>6}{'ctx':>6}"
          f"{'非嵌入参数':>13}{'嵌入参数':>11}{'总参数':>12}")
    rows = {}
    for name in SCALES:
        r = report(name)
        emb = r.embedding(args.vocab)
        tot = r.total(args.vocab)
        rows[name] = (r, tot)
        print(f"{name:<3}{r.n_layer:>4}{r.n_head:>4}{r.n_embd:>6}{r.block_size:>6}"
              f"{r.non_embedding:>13,}{emb:>11,}{tot:>12,}")

    print()
    print("=" * 88)
    print("词表大小如何改变总参数（L 档）—— 这就是必须做参数对齐的那个混淆")
    print("=" * 88)
    rl = report("L")
    print(f"{'分词器':<10}{'词表':>8}{'嵌入参数':>12}{'总参数':>13}{'相对 char 多出':>16}")
    base = rl.total(VOCABS["char"])
    for name, v in VOCABS.items():
        tot = rl.total(v)
        print(f"{name:<10}{v:>8,}{rl.embedding(v):>12,}{tot:>13,}{tot - base:>+16,}")

    print()
    print("=" * 96)
    print(f"训练预算（Chinchilla {TOKENS_PER_PARAM} token/参数；¥{args.price_per_gpu_hour}/卡时）")
    print("=" * 96)
    print(f"{'档':<4}{'总参数':>13}{'token 预算':>14}{'FLOPs':>11}"
          f"{'假设吞吐':>10}{'卡时/run':>10}{'¥/run':>9}{'6×3 全量卡时':>14}{'6×3 全量¥':>12}")
    grand = 0.0
    for name in SCALES:
        r, tot = rows[name]
        tokens = tot * TOKENS_PER_PARAM
        # ⚠️ 传 vocab_size：输出投影（d→V）每 token 6·V·d，按非嵌入参数算的 6ND
        #    不含它。漏掉会让大词表分词器的算力被低估约 23%，破坏「等算力」前提。
        fl = train_flops(r.non_embedding, int(tokens), r.n_layer, r.n_embd,
                         r.block_size, vocab_size=args.vocab)
        tf = ASSUMED_TFLOPS[name]
        gh = gpu_hours(fl, tf)
        full = gh * TOKENIZERS * SEEDS
        grand += full
        print(f"{name:<4}{tot:>13,}{tokens:>14,}{fl:>11.2e}"
              f"{tf:>8.0f}TF{gh:>10.2f}{cost_cny(gh, args.price_per_gpu_hour):>9.2f}"
              f"{full:>14,.0f}{full * args.price_per_gpu_hour:>12,.0f}")

    print()
    print("=" * 96)
    print(f"显存估算（batch={args.batch}，seq=block_size，词表={args.vocab:,}）")
    print("=" * 96)
    print(f"{'档':<4}{'参数+梯度+优化器':>17}{'逐层激活':>11}{'logits':>10}"
          f"{'合计':>10}{'A800 80GB':>18}")
    for name in SCALES:
        r, tot = rows[name]
        m = training_memory(tot, args.vocab, args.batch, r.block_size, r.n_layer, r.n_embd)
        verdict = ("绰绰有余" if m.total_gib < 45
                   else ("偏紧，可用梯度检查点" if m.total_gib < 75 else "装不下"))
        print(f"{name:<4}{m.params_gib:>15.2f}GB{m.activations_gib:>9.2f}GB"
              f"{m.logits_gib:>8.2f}GB{m.total_gib:>8.2f}GB{verdict:>18}")
    print()
    print("⚠️ logits 一项与**词表**成正比，是分词器比较里最容易漏算的成本。")
    print("   L 档在不同词表下的 logits 占用：")
    for label, v in VOCABS.items():
        m = training_memory(rows["L"][1], v, args.batch, SCALES["L"]["block_size"],
                            SCALES["L"]["n_layer"], SCALES["L"]["n_embd"])
        print(f"     {label:<10} V={v:>6,}   logits {m.logits_gib:>6.2f}GB   "
              f"合计 {m.total_gib:>6.2f}GB")
    print("   （本项目当前用朴素 F.cross_entropy，即 fp32 上采样 + fp32 梯度都在显存里；"
          "若换成融合/分块 CE 可降到约 1/5。）")

    print()
    print(f"三档（S/M/L）全量合计 ≈ {sum(gpu_hours(train_flops(rows[n][0].non_embedding, int(rows[n][1] * TOKENS_PER_PARAM), rows[n][0].n_layer, rows[n][0].n_embd, rows[n][0].block_size), ASSUMED_TFLOPS[n]) for n in ('S', 'M', 'L')) * TOKENIZERS * SEEDS:,.0f} 卡时")
    print(f"五档（S/M/L/XL/1B）全量合计 ≈ {grand:,.0f} 卡时 ≈ ¥{grand * args.price_per_gpu_hour:,.0f}")
    print()
    print(f"代价对比：1B 档单次 run = {gpu_hours(train_flops(rows['1B'][0].non_embedding, int(rows['1B'][1] * TOKENS_PER_PARAM), rows['1B'][0].n_layer, rows['1B'][0].n_embd, rows['1B'][0].block_size), ASSUMED_TFLOPS['1B']):.0f} 卡时；"
          f"S+M+L 三档全量 = {sum(gpu_hours(train_flops(rows[n][0].non_embedding, int(rows[n][1] * TOKENS_PER_PARAM), rows[n][0].n_layer, rows[n][0].n_embd, rows[n][0].block_size), ASSUMED_TFLOPS[n]) for n in ('S', 'M', 'L')) * TOKENIZERS * SEEDS:,.0f} 卡时")


if __name__ == "__main__":
    main()
