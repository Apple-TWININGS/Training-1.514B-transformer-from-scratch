"""熵驱动动态分块 + BPE —— BLT 里**能当分词器用的那部分**。

要写进论文的立场
----------------
完整 BLT（局部编码器 + 潜在 transformer + 局部解码器）改的是**架构**：它把序列建模的
一部分搬进了分词器本身，因而在本项目的等算力协议下**不可比**（比的不再是分词粒度，
而是谁多长了一个网络）。所以这条臂只取其中可以被当作分词器的那一层：

    逐字节熵 → 动态块边界 → **块内** BPE

这正是 Hu et al. 2025（entropy-driven pre-tokenization for BPE）站的位置，而他们自己
写明「接进 LLM 训练」是 future work。本模块把那一层接到本仓库的 spec 上，于是它能和
``char`` / ``byte`` / ``bpe`` / ``subchar`` 在**同一套等算力协议**下跑。

两个必须显式声明的选择
----------------------
1. **熵源是 order-2 字节 n-gram，不是 transformer**（见 ``data.entropy_patch.NGramByteEntropy``）。
   理由有两条，都是硬的：熵源不能是被比较的模型之一；分块要在无 GPU 的离线路径上对整份
   语料复现。代价是这条臂**不**衡量 BLT 的建模质量 —— θ 是按「平均块长」校准的，粒度
   因此被控住，这条臂检验的是**边界落在哪里**。这一点必须写进论文的 Limitations。
2. **块是「预分词单位」**：BPE 的 merge **只在块内**学习、也**只在块内**应用。训练时每个
   块作为一条独立的训练序列喂给 BpeTrainer（跨块不会产生 merge），编码时逐块编码。
   两边口径一致，这是这条臂成立的全部理由 —— 一旦有 merge 跨过边界，它就退化成
   普通的 byte-level BPE，只是慢一些，而结果看起来完全正常。

⚠️ 一条容易踩的坑：块边界按**字节**给出，必须按字符对齐（``char_aligned_patches``），
否则会有 3 字节的中文字被从中间切开，块内 BPE 于是产出半个字符的字节序列 —— 字节守恒
仍然成立、BPB 的分母也仍然对，但这条臂就悄悄变成了「byte 分词器的一种」，
和论文 §5.5 量化的那个问题混在一起。
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import sys
from typing import Iterable, Iterator

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.entropy_patch import (  # noqa: E402
    NGramByteEntropy,
    EntropyPatcher,
    calibrate_threshold,
    char_aligned_patches,
    patch_words,
)
from data.tokenizers import TokenizerBundle, TokenizerMeta  # noqa: E402

#: 落盘文件名。``load_bundle`` 靠 ``entropybpe.json`` 认出这条臂（与 subchar 同一套做法：
#: 「加载」只能有一个入口，否则每个调用点各自猜，猜错的表现是静默算错 BPB）。
CONFIG_NAME = "entropybpe.json"
ENTROPY_NAME = "entropy.npz"

#: 目标平均块长（**字节**/块）。这是这条臂的「粒度旋钮」，与 BPE 词表大小一起决定
#: 每 token 覆盖多少字节 —— 也就是与其它臂可比的那个量。
DEFAULT_TARGET_MEAN_BYTES = 4.0
DEFAULT_ENTROPY_ORDER = 2
DEFAULT_ENTROPY_ALPHA = 0.5
#: 训练熵模型最多看多少**字符**。order-2 的计数表大小与样本量无关（固定 65,536 行），
#: 200 万字符已足够把常用上下文统计稳；再多大只是白烧 CPU。
DEFAULT_ENTROPY_SAMPLE_CHARS = 2_000_000
#: 校准 θ 用的字符数。θ 只依赖熵的**分布**，几十万字符足够。
CALIB_CHARS = 200_000
#: 编码/分词时的切片长度（**字符**）。切片是为了不让 ``patch_words`` 在大分片上
#: 一次性产出上千万个 Python 字符串（那是 GB 级内存）。切片会造成「缝合处」的
#: 冷启动边界，因此**训练与编码必须用同一个切片长度**，见 :func:`iter_patch_words`。
DEFAULT_CHUNK_CHARS = 1 << 20


def iter_patch_words(
    patcher: EntropyPatcher, text: str, chunk_chars: int = DEFAULT_CHUNK_CHARS
) -> Iterator[str]:
    """文本 → 块（BPE 的「词」）的生成器，按 ``chunk_chars`` 切片产出。

    切片**只**改变缝合处那一两个块的边界（切片的开头是冷启动，必然是一个块起点）。
    确定性的：同一 ``(text, chunk_chars)`` 永远给出同一串词。训练与编码走同一个函数、
    同一个 ``chunk_chars``，所以「BPE 见过的块」与「编码时的块」口径一致。
    """
    if not text:
        return
    step = int(chunk_chars) if chunk_chars and chunk_chars > 0 else len(text)
    for i in range(0, len(text), step):
        yield from patch_words(patcher, text[i : i + step])


class EntropyBpeBundle(TokenizerBundle):
    """熵动态分块 + 块内 byte-level BPE。

    继承 :class:`~data.tokenizers.TokenizerBundle`：底层的 HF 分词器就是一个普通的
    byte-level BPE，所以词表、解码、字节表全都复用同一套经过守恒自检的实现；
    这条臂唯一**新增**的是「先分块、再逐块编码」这一步。少写一份字节记账 =
    少一个把 BPB 分母算歪的地方。
    """

    def __init__(
        self,
        tok,
        meta: TokenizerMeta,
        entropy: NGramByteEntropy,
        threshold: float,
        target_mean_bytes: float = DEFAULT_TARGET_MEAN_BYTES,
        chunk_chars: int = DEFAULT_CHUNK_CHARS,
        stats: dict | None = None,
    ):
        super().__init__(tok, meta)
        self.entropy = entropy
        self.threshold = float(threshold)
        self.target_mean_bytes = float(target_mean_bytes)
        self.chunk_chars = int(chunk_chars)
        self.stats = dict(stats or {})
        self._patcher = EntropyPatcher(entropy, self.threshold)

    # ------------------------------------------------------------ 字节表
    def _byte_length_of(self, token_str: str) -> int:
        """与 ``bpe`` 同族：ByteLevel 映射下 token 字符串的**字符数**即字节数。

        基类按 family 分派，而 ``entropybpe`` 不在它的已知表里 —— 不覆盖这里会
        **静默**落到 char 分支（``len(token_str.encode())``），中文 token 的字节数
        直接虚高 3 倍，BPB 分母跟着错，而守恒自检恰好也会失败（这里能兜住）。
        """
        return len(token_str)

    # -------------------------------------------------------------- 分块
    def patch_words(self, text: str) -> list[str]:
        """文本 → 块列表（BPE 的「词」）。用于诊断与「块即预分词单位」的验证。"""
        return list(iter_patch_words(self._patcher, text, self.chunk_chars))

    def patches(self, text: str) -> list[tuple[int, int]]:
        """块边界（**字节**区间），按切片拼接，严格铺满整段文本。"""
        out: list[tuple[int, int]] = []
        off = 0
        step = self.chunk_chars if self.chunk_chars > 0 else len(text)
        for i in range(0, len(text), step) if text else ():
            piece = text[i : i + step]
            out.extend(
                (off + s, off + e) for s, e in char_aligned_patches(self._patcher, piece)
            )
            off += len(piece.encode("utf-8"))
        return out

    def mean_patch_bytes(self, text: str) -> float:
        if not text:
            return 0.0
        n = len(self.patch_words(text))
        return len(text.encode("utf-8")) / max(1, n)

    # -------------------------------------------------------------- 编码
    def encode_units(self, words) -> list[int]:
        """把给定的**块**逐块独立编码后拼起来 —— 这就是本臂的定义本身。

        块是预分词单位：块内 BPE 自由 merge，块与块之间**不 merge**。所以整体编码
        恰好等于「逐块独立编码再拼接」，而这条等式就是「没有 merge 跨过边界」的判据
        （跨了的话整体会更短）。

        ⚠️ 别把 ``encode_units([w])`` 与 ``encode(w)`` 混为一谈：后者会把 ``w`` 当作
        一段**新文本**重新分块，而块首几个字节在孤立状态下没有上下文（冷启动），
        可能多切出边界来。两者不等是**设计**，不是 bug（见 test_entropybpe.py 里那条
        记录该不对称的测试）。
        """
        words = list(words)
        if not words:
            return []
        out: list[int] = []
        for enc in self._tok.encode_batch(words):
            out.extend(enc.ids)
        return out

    def _encode_text(self, text: str) -> list[int]:
        out: list[int] = []
        if not text:
            return out
        step = self.chunk_chars if self.chunk_chars > 0 else len(text)
        for i in range(0, len(text), step):
            out.extend(self.encode_units(iter_patch_words(self._patcher, text[i : i + step], step)))
        return out

    def encode(self, text: str) -> list[int]:
        return self._encode_text(text)

    def encode_batch(self, texts) -> list[list[int]]:
        # 逐条走同一个 ``encode``：批处理在这里唯一的收益是少几次 Python 调用，
        # 而不一致的批/单条编码会让「缓存里的 id」和「现场算的 id」分叉 —— 那正是
        # 会静默算错 BPB 的那类事故。
        return [self._encode_text(t) for t in texts]

    # ------------------------------------------------------------ 持久化
    def config(self) -> dict:
        return {
            "threshold": self.threshold,
            "target_mean_bytes": self.target_mean_bytes,
            "chunk_chars": self.chunk_chars,
            "entropy_order": self.entropy.order,
            "entropy_alpha": self.entropy.alpha,
            "entropy_bytes": int(self.entropy.n_bytes),
            "entropy_seen_keys": int(self.entropy.seen_keys),
            "stats": self.stats,
        }

    def save(self, out_dir) -> pathlib.Path:
        out = super().save(out_dir)          # tokenizer.json + meta.json
        self.entropy.save(out / ENTROPY_NAME)
        (out / CONFIG_NAME).write_text(
            json.dumps(self.config(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return out

    @classmethod
    def load(cls, in_dir) -> "EntropyBpeBundle":
        from tokenizers import Tokenizer

        src = pathlib.Path(in_dir)
        tok = Tokenizer.from_file(str(src / "tokenizer.json"))
        meta = TokenizerMeta(**json.loads((src / "meta.json").read_text(encoding="utf-8")))
        cfg = json.loads((src / CONFIG_NAME).read_text(encoding="utf-8"))
        entropy = NGramByteEntropy.load(src / ENTROPY_NAME)
        bundle = cls(
            tok,
            meta,
            entropy,
            cfg["threshold"],
            cfg.get("target_mean_bytes", DEFAULT_TARGET_MEAN_BYTES),
            chunk_chars=cfg.get("chunk_chars", DEFAULT_CHUNK_CHARS),
            stats=cfg.get("stats"),
        )
        bundle.assert_conservation()
        return bundle

    def __repr__(self) -> str:
        return (
            f"EntropyBpeBundle(name={self.name!r}, vocab_size={self.vocab_size}, "
            f"θ={self.threshold:.4f}, 目标 {self.target_mean_bytes} B/块)"
        )


# ---------------------------------------------------------------------------
# 构建
# ---------------------------------------------------------------------------
def _head_and_rest(
    train_text: str | None, train_iter: Iterable[str] | None, cap: int
) -> tuple[str, Iterator[str]]:
    """取出熵模型/校准用的头部文本，并把**剩下的流原样接回去**。

    为什么不能就地 ``for chunk in train_iter`` 然后 break：``train_iter`` 是生成器，
    断在半路就把剩下的语料丢了 —— BPE 的 merge 只是少学一点（不报错），而这条臂与
    其它臂的差别恰好是「merge 在什么范围内学」，静默少喂语料等于悄悄改了实验条件。
    所以这里把没吃完的那个 chunk 的**尾巴**用 ``itertools.chain`` 接回去。
    """
    if train_iter is None:
        text = train_text or ""
        return text[:cap], iter((text[cap:],) if len(text) > cap else ())
    parts: list[str] = []
    total = 0
    it = iter(train_iter)
    for chunk in it:
        need = cap - total
        if len(chunk) >= need:
            parts.append(chunk[:need])
            tail = chunk[need:]
            return "".join(parts), itertools.chain((tail,) if tail else (), it)
        parts.append(chunk)
        total += len(chunk)
    return "".join(parts), iter(())


def build_entropybpe(
    *,
    vocab_size: int,
    train_text: str | None = None,
    train_iter: Iterable[str] | None = None,
    target_mean_bytes: float = DEFAULT_TARGET_MEAN_BYTES,
    entropy_order: int = DEFAULT_ENTROPY_ORDER,
    entropy_alpha: float = DEFAULT_ENTROPY_ALPHA,
    entropy_sample_chars: int = DEFAULT_ENTROPY_SAMPLE_CHARS,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    vocab_source: str = "train",
    check: bool = True,
) -> EntropyBpeBundle:
    """构建 ``entropybpe`` 分词器。

    流程（四步，顺序不能换）：

    1. 取头部文本 → 训练 order-k 字节熵模型（纯计数）；
    2. 在头部样本上**校准 θ**，使平均块长命中 ``target_mean_bytes``；
    3. 把训练文本切成块，**块作为 BPE 的训练序列**学 merge（跨块不会产生 merge）；
    4. 打包成 bundle 并做字节守恒自检。

    ``train_iter`` 只会被消费一遍（大语料不能物化两次）。

    ⚠️ 熵样本是训练流的**头部** —— 样本必须**能代表全语料**。理由不是「统计量不够准」，
    而是这条臂的机制：熵模型没见过的内容一律取均匀先验（惊讶度最高），于是**每个字节
    都成为块边界**，那段文本就被切成了单字节块。实测：用 64 个纯汉字的头部训熵、
    然后喂英文语料，BPE 一条英文 merge 都学不到（词表里最长的 ASCII token 长度是 1），
    整条臂对英文**静默退化成 byte 分词器**。所以：分片顺序要打散（别让头部只落在一个
    领域上），并且 ``stats["calib_mean_bytes_per_patch"]`` 要看一眼。
    """
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if train_iter is None and not train_text:
        raise ValueError("entropybpe 需要 train_text 或 train_iter")
    if not vocab_size or int(vocab_size) <= 256:
        raise ValueError(f"entropybpe 的 vocab_size 必须 > 256，收到 {vocab_size}")

    head, rest = _head_and_rest(train_text, train_iter, int(entropy_sample_chars))
    if not head:
        raise ValueError("entropybpe 拿到的训练文本为空，无法建熵模型")

    # ---- 1) 熵模型 ----
    entropy = NGramByteEntropy(order=int(entropy_order), alpha=float(entropy_alpha))
    entropy.observe_text(head)
    entropy.finalize()

    # ---- 2) 校准 θ ----
    calib = head[:CALIB_CHARS]
    theta = calibrate_threshold(entropy.entropies(calib), float(target_mean_bytes))
    patcher = EntropyPatcher(entropy, theta)

    # ---- 3) BPE 只在块内学 merge ----
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    def words() -> Iterator[str]:
        """喂给 BpeTrainer 的训练序列 —— 每条是一个**块**。

        每条块都是独立的训练序列，这是跨块 merge 学不出来的全部原因；顺序与内容
        必须与编码时一致（同一个 ``iter_patch_words``、同一个 ``chunk_chars``）。
        """
        yield from iter_patch_words(patcher, head, chunk_chars)
        for chunk in rest:
            yield from iter_patch_words(patcher, chunk, chunk_chars)

    counted = {"words": 0, "chars": 0}

    def counted_words() -> Iterator[str]:
        """包一层只为统计：BPE 到底吃到了多少块 —— 静默少喂语料看不出来。"""
        for w in words():
            counted["words"] += 1
            counted["chars"] += len(w)
            yield w

    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<pad>"],
        show_progress=False,
    )
    tok.train_from_iterator(counted_words(), trainer)

    # ---- 4) 诊断量（都算在校准样本上，可复现）----
    n_words = len(patch_words(patcher, calib))
    stats = {
        "calib_chars": len(calib),
        "calib_bytes": len(calib.encode("utf-8")),
        "calib_patches": n_words,
        "calib_mean_bytes_per_patch": round(
            len(calib.encode("utf-8")) / max(1, n_words), 4
        ),
        # BPE 实际吃到的块数/字符数：与 head+rest 的总量对不上就说明训练流被截了
        # （「少喂一点语料」不会有任何报错，只会让这条臂的实验条件与别处不同）
        "train_words": counted["words"],
        "train_chars": counted["chars"],
        "entropy_sample_chars": len(head),
    }

    bundle = EntropyBpeBundle(
        tok,
        TokenizerMeta(
            family="entropybpe",
            name=f"entropybpe-{int(vocab_size)}",
            vocab_size=tok.get_vocab_size(),
            vocab_source=vocab_source,
            trained_on=(
                f"熵模型 = order-{int(entropy_order)} 字节 n-gram（只看 {vocab_source} 文本头部 "
                f"{len(head):,} 字符）；θ={theta:.4f} 按平均 {target_mean_bytes} 字节/块校准；"
                f"BPE 的 merge 只在**块内**学习"
            ),
            special_tokens=["<pad>"],
        ),
        entropy,
        theta,
        target_mean_bytes,
        chunk_chars=chunk_chars,
        stats=stats,
    )

    # 词表利用率：块内编码必然用不满所有 merge —— 这是这条臂的**结构性代价**，
    # 不量出来就会被当成「词表大小一样所以可比」，而实际上有效词表更小。
    probe_ids = bundle.encode(calib)
    used = len({i for i in probe_ids if i != bundle._tok.token_to_id("<pad>")})
    stats["probe_used_token_ids"] = used
    stats["probe_used_ratio"] = round(used / max(1, bundle.vocab_size), 4)
    stats["probe_tokens"] = len(probe_ids)
    stats["probe_bytes_per_token"] = round(
        len(calib.encode("utf-8")) / max(1, len(probe_ids)), 4
    )

    if check:
        bundle.assert_conservation()
    return bundle


def main() -> int:
    from console_utf8 import enable_utf8_output

    enable_utf8_output()
    p = argparse.ArgumentParser(
        description="熵驱动动态分块的块统计（不训练 BPE，只为看粒度）"
    )
    p.add_argument("--text", default=None, help="直接给一段文本")
    p.add_argument("--corpus", default=None, help="从文件读文本")
    p.add_argument("--order", type=int, default=DEFAULT_ENTROPY_ORDER)
    p.add_argument("--alpha", type=float, default=DEFAULT_ENTROPY_ALPHA)
    p.add_argument("--target-mean-bytes", type=float, default=DEFAULT_TARGET_MEAN_BYTES)
    p.add_argument("--show", type=int, default=12, help="打印前 N 个块")
    args = p.parse_args()

    if args.corpus:
        text = pathlib.Path(args.corpus).read_text(encoding="utf-8")
    else:
        text = args.text or "汉字组合性：清华大学计算机系，2024 年。熵驱动分块。"
    if not text:
        print("没有文本")
        return 1

    ent = NGramByteEntropy(order=args.order, alpha=args.alpha)
    ent.observe_text(text)
    ent.finalize()
    theta = calibrate_threshold(ent.entropies(text), args.target_mean_bytes)
    patcher = EntropyPatcher(ent, theta)
    patcher.assert_covers(text)
    words = patch_words(patcher, text)

    n_bytes = len(text.encode("utf-8"))
    print(f"  熵源 {ent!r}")
    print(f"  文本 {len(text):,} 字符 / {n_bytes:,} 字节，{len(words)} 块")
    print(
        f"  θ={theta:.4f}（目标 {args.target_mean_bytes} 字节/块，"
        f"实际 {n_bytes / max(1, len(words)):.2f}）"
    )
    print(f"  铺满 + 不重叠 ✓；块示例：{words[: args.show]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
