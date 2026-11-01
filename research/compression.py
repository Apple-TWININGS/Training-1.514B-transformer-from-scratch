"""``research/compression.py`` —— 实测各分词器的压缩率，并据此核算 epoch 预算。

为什么必须有这个模块
--------------------
「等算力协议」（所有分词器跑相同的 steps × batch × seq_len）意味着**token 数相同**。
但相同的 token 数对应**不同的文本量**：

    char  1 token ≈ 1 个汉字   → 2B token 要读 2B 个汉字
    byte  1 token = 1 个字节   → 2B token 只读 0.8B 个汉字
    bpe   1 token ≈ k 个字节   → 居中

于是每个分词器对语料的 **epoch 数差异可达 5–10 倍**。这不是 bug，恰恰是「细粒度分词
每步覆盖文本更少」这一权衡的直接体现。但它带来两个必须量化、必须披露的后果：

1. **≤10 epoch 的场馆惯例**（多届小规模 LM 共享任务的硬性入场条件）。超了就必须
   缩 token 预算，或改投不设该限制的通道。
2. **差异过拟合**：epoch 高的分词器见过更多遍数据，可能靠记忆而非泛化取胜，
   从而污染「分词粒度」这个自变量。

这两个后果都要求同一件事：**先知道真实压缩率**。曾经的估算法（按经验猜
chars/token）会得出偏差数倍的 epoch 表，进而把实验设计做歪。本模块用真实分词器
编码真实语料来测，不猜。

偏差方向（重要）
----------------
BPE 词表只在**训练集的前若干分片**上学习（``--train-shards``），而正式训练时会在
整个 train split 上学。用更少数据学出的词表 merge 质量略差 ⇒ 测得的
``tokens/char`` **偏高** ⇒ 推出 ``corpus_tokens`` 偏高 ⇒ **``epochs`` 偏低**。

也就是说本模块**低估** epoch。安全方向恰好相反，因此判断「是否超过 10 epoch」时
必须留余量：把 ``--train-shards`` 调大以减小偏差，或直接取低于 10 的预算。

测量集始终取自 ``val-*.txt``，与词表学习用的 train 分片不相交。

用法::

    python -m research.compression --corpus corpus/wiki-330m --tokens-budget 2e9

    # 自定义词表 / 训练分片数（分片越多越慢，但压缩率估计更稳）
    python -m research.compression --corpus corpus/wiki-330m --train-shards 2 --vocabs 4000,8000,16000,32000
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from data.tokenizers import TokenizerBundle, build_from_spec
from console_utf8 import enable_utf8_output

__all__ = [
    "CompressionRow",
    "ParamRow",
    "measure",
    "param_table",
    "format_table",
    "format_param_table",
    "DEFAULT_SPECS",
]

# 与 research/scales.py 的 VOCABS 对应，外加 char / byte 两个端点
DEFAULT_SPECS = ["byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000"]

_CHUNK = 1 << 20  # 1 MiB 文本块，供 Rust 侧流式消费


def _iter_text(path: Path, chunk: int = _CHUNK) -> Iterator[str]:
    """逐块读取一个 UTF-8 文本文件。"""
    with path.open("r", encoding="utf-8") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                return
            yield block


def _shard_files(corpus: Path, split: str) -> list[Path]:
    """定位 ``{split}-*.txt`` 分片。

    ``data.pipeline`` 把分片写在语料目录的 ``raw/`` 子目录下；这里同时接受写在根目录的
    布局（早期产物 / 手工整理过的语料），避免因目录布局变化而静默测不到东西。
    """
    for base in (corpus / "raw", corpus):
        found = sorted(base.glob(f"{split}-*.txt"))
        if found:
            return found
    return []


@dataclass
class CompressionRow:
    """一个分词器的压缩率与 epoch 预算。"""

    name: str
    vocab_size: int
    tokens_per_char: float
    bytes_per_token: float
    corpus_tokens: int
    epochs: float

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "vocab_size": self.vocab_size,
            "tokens_per_char": round(self.tokens_per_char, 4),
            "bytes_per_token": round(self.bytes_per_token, 3),
            "corpus_tokens": self.corpus_tokens,
            "epochs": round(self.epochs, 3),
        }


def measure(
    corpus: str | Path,
    *,
    tokens_budget: float,
    specs: Iterable[str] = DEFAULT_SPECS,
    train_shards: int = 2,
    measure_chars: int = 2_000_000,
) -> list[CompressionRow]:
    """实测每个分词器的压缩率，并换算成给定 token 预算下的 epoch 数。

    Args:
        corpus: ``data.pipeline sample`` 产出的目录语料（含 ``manifest.json``）。
        tokens_budget: 等算力协议下每个 run 消费的 token 数，如 ``2e9``。
        specs: 分词器描述列表，见 :func:`data.tokenizers.build_from_spec`。
        train_shards: 用前几个 train 分片训练 BPE（只影响词表质量，不影响结论）。
        measure_chars: 在 val 分片上编码多少字符来测压缩率。

    Returns:
        每个分词器一行，按 ``specs`` 顺序。
    """
    corpus = Path(corpus)
    if not corpus.is_dir():
        raise FileNotFoundError(f"语料目录不存在: {corpus}")

    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    per_split = manifest.get("stats", {}).get("per_split", {})
    train_chars = per_split.get("train", {}).get("chars")
    if not train_chars:
        raise ValueError(f"{corpus}/manifest.json 缺少 stats.per_split.train.chars")

    train_files = _shard_files(corpus, "train")
    val_files = _shard_files(corpus, "val")
    if not train_files or not val_files:
        raise FileNotFoundError(f"{corpus} 下找不到 train-*.txt 或 val-*.txt")

    # ---- 训练用的文本流：只取训练集，且只取前若干分片（分词器学习用）----
    def train_iter() -> Iterator[str]:
        for p in train_files[:train_shards]:
            yield from _iter_text(p)

    # ---- 测量用的文本：独立的 val 分片，避免在训练文本上测压缩率 ----
    sample_parts: list[str] = []
    got = 0
    for p in val_files:
        text = p.read_text(encoding="utf-8")
        take = text[: measure_chars - got]
        sample_parts.append(take)
        got += len(take)
        if got >= measure_chars:
            break
    sample = "".join(sample_parts)
    sample_bytes = len(sample.encode("utf-8"))

    rows: list[CompressionRow] = []
    for spec in specs:
        # 进度输出：BPE 训练在大语料上要几分钟且**很吃内存**（byte-level trainer 要
        # 在内存里建唯一词表），没有进度就只能干等，也看不出是卡住还是正常。
        print(f"  [{spec}] 训练中…", flush=True)
        # char 的词表取自**整份语料**（训练+验证）的字符集合，理由见 data/tokenizers.py
        # 的模块 docstring：避免 OOV 不对称被误读成分词粒度效应。
        bundle: TokenizerBundle = build_from_spec(
            spec,
            train_iter=train_iter() if not spec.startswith(("char", "byte")) else None,
            vocab_iter=(_iter_text(p) for p in train_files + val_files)
            if spec == "char"
            else None,
            check=True,
        )
        ids = bundle.encode(sample)
        n_tok = len(ids)
        # 守恒自检已由 build 完成；这里再核一次总字节，确认分母可靠。
        # ⚠️ 特殊 token（<pad> 等）的字节数在表里恒为 0，但正文里字面出现的
        # `<pad>` 会被编码成那个 id 并原样解码回来 ⇒ 差额恰好等于它的字面字节数。
        # 这种缺口**不影响分母**（分母用的是原文字节 sample_bytes），可是必须
        # 点名报出来：真正的分词 bug 长得跟它一模一样，不能靠放宽阈值混过去。
        counted = bundle.total_bytes(ids)
        gap = sample_bytes - counted
        blamed = bundle.special_gap_bytes(ids)
        if gap != blamed:
            raise AssertionError(
                f"[{bundle.name}] 字节守恒失败: {counted} != {sample_bytes}"
                f"（缺口 {gap}，字面特殊 token 只能解释 {blamed}）"
            )
        if gap:
            print(
                f"  [{bundle.name}] 缺口 {gap} 字节全部来自字面出现的特殊 token，"
                f"分母不受影响",
                flush=True,
            )

        tokens_per_char = n_tok / len(sample)
        bytes_per_token = sample_bytes / n_tok
        corpus_tokens = int(round(train_chars * tokens_per_char))
        print(
            f"  [{spec}] → {tokens_per_char:.3f} token/字符, "
            f"{bytes_per_token:.2f} 字节/token, 语料 {corpus_tokens:,} token, "
            f"{tokens_budget / corpus_tokens:.2f} epoch",
            flush=True,
        )
        rows.append(
            CompressionRow(
                name=bundle.name,
                vocab_size=bundle.vocab_size,
                tokens_per_char=tokens_per_char,
                bytes_per_token=bytes_per_token,
                corpus_tokens=corpus_tokens,
                epochs=tokens_budget / corpus_tokens,
            )
        )

    return rows


@dataclass
class ParamRow:
    """某一规模档下，各分词器带来的参数量差异（**这就是要控制的那个混淆**）。

    「等算力协议」对齐的是**非嵌入参数**：Transformer 主体的矩阵形状与词表无关，
    因此各分词器的主体完全相同。但**嵌入层**随词表线性增长，总参数量因此不同 ——
    这个差异必须报出来，否则「分词粒度」与「模型大小」两个变量就混在一起了。
    """

    name: str
    vocab_size: int
    non_embedding: int
    positional: int
    embedding: int
    total: int
    extra_vs_min: int

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "vocab_size": self.vocab_size,
            "non_embedding": self.non_embedding,
            "positional": self.positional,
            "embedding": self.embedding,
            "total": self.total,
            "extra_vs_min": self.extra_vs_min,
        }


def param_table(rows: list[CompressionRow], tier: str = "L") -> list[ParamRow]:
    """按各分词器**实测词表大小**算参数量，暴露嵌入层带来的总参数差异。

    用实测词表而不是假设值：``char`` 在中文维基上会得到两万多个字（含大量生僻字），
    与「char ≈ 6000 字」的常见假设差三倍多，直接改变嵌入层占比。
    """
    from research.scales import report as scale_report

    r = scale_report(tier)
    out = [
        ParamRow(
            name=row.name,
            vocab_size=row.vocab_size,
            non_embedding=r.non_embedding,
            positional=r.positional,
            embedding=r.embedding(row.vocab_size),
            total=r.total(row.vocab_size),
            extra_vs_min=0,
        )
        for row in rows
    ]
    if out:
        smallest = min(p.total for p in out)
        for p in out:
            p.extra_vs_min = p.total - smallest
    return out


def format_param_table(rows: list[ParamRow], tier: str) -> str:
    """渲染参数对齐表（论文必须报这张）。"""
    out = [
        f"{tier} 档：**非嵌入参数各分词器完全相同**（这是协议对齐的量），"
        f"差异全部来自嵌入层",
        "",
        "| 分词器 | 词表 | 非嵌入参数 | 位置嵌入 | 词嵌入 | 总参数 | 相对最小多出 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for p in rows:
        pct = 100.0 * p.extra_vs_min / max(1, p.total - p.extra_vs_min)
        out.append(
            f"| {p.name} | {p.vocab_size:,} | {p.non_embedding:,} | {p.positional:,} | "
            f"{p.embedding:,} | {p.total:,} | {p.extra_vs_min:+,} ({pct:+.1f}%) |"
        )
    return "\n".join(out)


def format_table(rows: list[CompressionRow], tokens_budget: float) -> str:
    """渲染成 markdown 表，可直接粘进论文。"""
    out = [
        f"等算力协议：每个 run 消费 {tokens_budget:,.0f} token；"
        f"语料 = 训练集字符数（见 manifest）",
        "",
        "| 分词器 | 词表 | token/字符 | 字节/token | 语料总 token | **epoch** |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        flag = " ⚠️" if r.epochs > 10 else ""
        out.append(
            f"| {r.name} | {r.vocab_size:,} | {r.tokens_per_char:.3f} | "
            f"{r.bytes_per_token:.2f} | {r.corpus_tokens:,} | {r.epochs:.2f}{flag} |"
        )
    worst = max(rows, key=lambda r: r.epochs) if rows else None
    if worst and worst.epochs > 10:
        safe = int(tokens_budget * 10.0 / worst.epochs // 32768) * 32768
        out += [
            "",
            f"⚠️ `{worst.name}` 达到 {worst.epochs:.2f} epoch，**超出 ≤10 epoch 的场馆惯例**。",
            f"   若要严格合规，token 预算需降到 ≈ {safe:,}（当前 {tokens_budget:,.0f}），"
            f"即 steps ≤ {safe // 32768:,}（batch 32 × seq 1024）。",
            "   该惯例只约束**共享任务的竞赛赛道**；常规投稿不受限，"
            "但仍必须在正文披露各分词器的 epoch 差异。",
        ]
    return "\n".join(out)


def main() -> None:
    enable_utf8_output()
    ap = argparse.ArgumentParser(description="实测分词器压缩率、epoch 预算与参数对齐")
    ap.add_argument("--corpus", required=True, help="目录语料，如 corpus/wiki-330m")
    ap.add_argument("--tokens-budget", type=float, default=2e9, help="每个 run 的 token 预算")
    ap.add_argument("--specs", default=",".join(DEFAULT_SPECS), help="逗号分隔的分词器列表")
    ap.add_argument("--train-shards", type=int, default=2, help="用前几个 train 分片训练 BPE")
    ap.add_argument("--measure-chars", type=int, default=2_000_000, help="测压缩率用的字符数")
    ap.add_argument("--tier", default="L", choices=["S", "M", "L", "XL", "1B"],
                    help="算参数对齐表用的规模档（见 research/scales.py）")
    ap.add_argument("--json-out", default=None, help="可选：把结果写成 JSON")
    args = ap.parse_args()

    rows = measure(
        args.corpus,
        tokens_budget=args.tokens_budget,
        specs=[s.strip() for s in args.specs.split(",") if s.strip()],
        train_shards=args.train_shards,
        measure_chars=args.measure_chars,
    )
    print(format_table(rows, args.tokens_budget))

    params = param_table(rows, tier=args.tier)
    print()
    print(format_param_table(params, args.tier))

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "tokens_budget": args.tokens_budget,
                    "corpus": args.corpus,
                    "tier": args.tier,
                    "compression": [r.as_dict() for r in rows],
                    "params": [p.as_dict() for p in params],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n已写入 {args.json_out}")


if __name__ == "__main__":
    main()
