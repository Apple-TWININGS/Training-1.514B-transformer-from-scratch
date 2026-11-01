"""``data/tokenizers.py`` — 研究级分词器（Rust 后端，多家族 × 多词表）

为什么必须替换 ``data/bpe.py``
------------------------------
``data/bpe.py`` 是教学级实现，两处硬伤在语料放大后不可用：

- ``train()``：把**全语料**每个相邻对存成 Python tuple 列表 → O(N) 内存；
  278KB 语料尚可，10–30B token 直接爆掉。
- ``encode()``：对每一次 merge 都整段重扫 → O(#merges × len) 纯 Python。

本模块基于 HuggingFace ``tokenizers``（Rust 后端），提供统一接口的三个家族。

家族
----
========  ==========================  ===================================
family    词表                        作用
========  ==========================  ===================================
``char``  语料中出现过的字符           字符级基线（细粒度一端）
``byte``  256 个 UTF-8 字节            最极端下界；永无 OOV
``bpe``   byte-level BPE，词表可配置   主要对照 {4k, 8k, 16k, 32k}
========  ==========================  ===================================

⚠️ BPB 的字节表 —— 本项目最容易出错的一处
-----------------------------------------
    BPB = (Σ 每 token 负对数似然[nat] / ln2) / 目标文本的 UTF-8 字节数

分母要求「每个 token 对应多少字节」。**错误算法极其隐蔽且后果严重**：

.. code-block:: python

    byte_len = len(tokenizer.decode([tid]).encode("utf-8"))   # ❌ 错

ByteLevel 预处理把字节映射成 unicode 字符，单个 token 往往是不完整的 UTF-8
序列；单独 ``decode`` 会得到 U+FFFD（3 字节），使字节数**系统性虚高**：

    文本                          真实字节   ❌错误   ✅正确
    清华大学计算机系                    24       33       24
    他走进房间，看见桌上有一本书。            45       81       45
    abc123 混合 English 文本            43       85       43

关键在于：**误差随粒度变细而增大**（token 越碎，被截断的 UTF-8 序列越多）。
也就是说，这个 bug 会系统性地惩罚细粒度分词器，从而**反转**本研究要测量的那个
排序 —— 直接伪造出论文结论。

正确算法（byte-level BPE）：token 字符串的字符数 == 字节数。

.. code-block:: python

    byte_len = len(token_string)      # ✅ ByteLevel 映射下每字符恰对应 1 字节

每个 :class:`TokenizerBundle` 在构建时都会做一次**守恒自检**：

    Σ byte_len[tid] for tid in encode(text)  ==  len(text.encode("utf-8"))

不通过即抛错，绝不静默产出错误的 BPB。

⚠️ 第二个坑：WordLevel 不能用于 char / byte 家族
------------------------------------------------
``models.WordLevel`` 把**整个 pre-token** 当作查表单位。配合 ``ByteLevel`` 或
``Split`` 时，pre-token 往往是多字符的，整串查不到就全部退化成 ``<unk>``：

    实测：WordLevel + Split 对 '清华大学计算机系' 只产出 **1** 个 token（应为 8）

正确做法是用 ``models.BPE(vocab=..., merges=[])``：BPE 会把 pre-token 拆到初始
字母表再逐个查表，merges 为空即「每个单位一个 token」。实测可正确得到 8 个 token。

词表构建与数据泄漏
------------------
- ``bpe``：merge 规则**只在训练集上**学习（否则分词器见过评测集，是硬伤）。
- ``char``：字符集合取自 ``vocab_text``（默认整份语料）。字符表是一个封闭的小集合，
  只取「字符是否存在」而不取频率，泄漏可忽略；这样做是为了**避免 OOV 不对称**——
  若评测集出现训练集没有的字，char 会退化成 ``<unk>`` 而 byte-level BPE 永无 OOV，
  这个不对称会被误读成「分词粒度」的效应。该选择在论文中需明确披露。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import torch

__all__ = [
    "FAMILIES",
    "TokenizerBundle",
    "build",
    "build_from_spec",
    "parse_spec",
    "pad_vocab",
    "BYTE_FAMILIES",
]

FAMILIES = ("char", "byte", "bpe", "subchar", "entropybpe")

# 这些家族的每个 token 恰对应 1 个字节，字节表因此是常数
BYTE_FAMILIES = ("byte",)

_CONSERVATION_PROBE = "清华大学计算机系\nThe quick brown fox 跳过了 3 只懒狗。𠀀"


@dataclass
class TokenizerMeta:
    """随分词器一起落盘的元信息。"""

    family: str
    name: str
    vocab_size: int
    vocab_source: str  # "train" | "full" | "bytes"
    trained_on: str  # 人类可读的训练来源说明
    special_tokens: list[str] = field(default_factory=list)
    # 词表被补齐到的目标大小（0 = 未补齐）。见 :func:`pad_vocab` ——
    # 这是让「等算力协议」真的成立的必要操作，不是装饰。
    vocab_pad: int = 0


class TokenizerBundle:
    """统一接口的分词器包装：编码、解码、以及 BPB 所需的字节表。

    Attributes:
        family: ``char`` / ``byte`` / ``bpe``
        name: 人类可读名，如 ``bpe-16000``
        vocab_size: 词表大小（含特殊 token）
    """

    def __init__(self, tokenizer, meta: TokenizerMeta):
        self._tok = tokenizer
        self.meta = meta
        self.family = meta.family
        self.name = meta.name
        self.vocab_size = meta.vocab_size
        self._byte_len: torch.Tensor | None = None

    # ---------------------------------------------------------------- 编码
    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text).ids

    def encode_batch(self, texts: Sequence[str]) -> list[list[int]]:
        return [e.ids for e in self._tok.encode_batch(list(texts))]

    def decode(self, ids: Iterable[int]) -> str:
        """还原文本。

        ``char`` 家族自行拼接 token 字符串：BPE 模型的默认解码器会在 token 间插空格，
        对逐字符词表会把原文打散；这里显式处理，保证 roundtrip 精确。
        """
        ids = list(ids)
        if self.family == "char":
            if getattr(self, "_id_to_tok", None) is None:
                self._id_to_tok = {v: k for k, v in self._tok.get_vocab().items()}
            specials = set(self.meta.special_tokens)
            return "".join(
                t
                for i in ids
                if (t := self._id_to_tok.get(i)) is not None and t not in specials
            )
        return self._tok.decode(ids)

    def __len__(self) -> int:
        return self.vocab_size

    @property
    def model_vocab_size(self) -> int:
        """**模型**应当使用的词表大小（``>= vocab_size``）。

        与 ``vocab_size`` 分开，是因为补齐（:func:`pad_vocab`）只扩大模型的嵌入矩阵，
        不改分词器本身。建模型、算参数量、算每 token 算力时用这个；
        编码与解码永远按真实词表走。

        两者不区分会直接算错两件事：嵌入参数量（V×d）与输出投影的 FLOPs（∝V）——
        而它们正是「等算力协议」要对齐的两个量。
        """
        return self.meta.vocab_pad or self.vocab_size

    # ------------------------------------------------------------ 字节表
    def byte_lengths(self, force: bool = False) -> torch.Tensor:
        """返回 ``(model_vocab_size,)`` 的 int64 张量：每个 token id 的 UTF-8 字节数。

        补齐（:func:`pad_vocab`）过的分词器，表长是补齐后的目标大小，真实 token
        之外的槽位恒为 0 —— 那些 id 永不出现在目标里；万一出现，
        :meth:`assert_conservation` 会抓到，而不是静默把分母算歪。

        特殊 token 记为 0（它们不应出现在评测目标里）。"""
        if self._byte_len is not None and not force:
            return self._byte_len

        vocab = self._tok.get_vocab()  # token_str -> id
        n_model = self.model_vocab_size
        table = torch.zeros(n_model, dtype=torch.long)

        # 特殊 token（<unk>/<pad> 等）字节数记 0：它们不应出现在评测目标里。
        # 若真的出现了，守恒自检会失败并显式报错，而不是静默把 BPB 算歪。
        special_ids: set[int] = set()
        try:
            special_ids.update(self._tok.get_added_tokens_decoder().keys())
        except Exception:  # 不同版本 API 差异，失败不影响主路径
            pass
        for name in self.meta.special_tokens:
            if name in vocab:
                special_ids.add(vocab[name])

        for token_str, tid in vocab.items():
            if tid in special_ids or tid < 0 or tid >= n_model:
                continue
            table[tid] = self._byte_length_of(token_str)

        self._byte_len = table
        return table

    def _byte_length_of(self, token_str: str) -> int:
        """单个 token 字符串 → 字节数。**族相关，是正确性的核心。**"""
        if self.family == "byte":
            # ByteLevel 映射下 1 字符 = 1 字节
            return 1
        if self.family == "bpe":
            # byte-level BPE：字符数即字节数
            # ⚠️ 绝不能用 len(self.decode([tid]).encode("utf-8"))，会得到 U+FFFD 虚高值
            return len(token_str)
        # char：token 就是一个真实字符，按其在 UTF-8 中的长度计
        return len(token_str.encode("utf-8"))

    def bytes_for(self, ids) -> torch.Tensor:
        """给定 token id 序列，返回每个 id 的字节数。"""
        t = torch.as_tensor(list(ids), dtype=torch.long)
        return self.byte_lengths()[t]

    def total_bytes(self, ids) -> int:
        return int(self.bytes_for(ids).sum())

    def special_gap_bytes(self, ids) -> int:
        """``ids`` 里**字面出现**的特殊 token 本应占的字节数（表里它们恒记 0）。

        语料正文真写着 ``<pad>`` 时会被编码成那个 id 并原样解码回来，于是总量
        正好少算它的字面字节数。这跟分词正确性无关，但必须单独点名 ——
        真正的分词 bug 长得跟它一模一样，不能靠放宽阈值蒙混过去。
        """
        vocab = self._tok.get_vocab()
        table = self.byte_lengths()
        t = torch.as_tensor(list(ids), dtype=torch.long)
        uniq, counts = torch.unique(t, return_counts=True)
        gap = 0
        for tid, n in zip(uniq.tolist(), counts.tolist()):
            if int(table[tid]) != 0:
                continue
            for name in self.meta.special_tokens:
                if vocab.get(name) == tid:
                    gap += len(name.encode("utf-8")) * n
                    break
        return gap

    # ---------------------------------------------------------- 守恒自检
    def default_probes(self) -> list[str]:
        """构造保证不 OOV 的自检文本。

        - ``byte`` / ``bpe``：byte-level，任何真实文本都在词表内，直接用固定探针。
        - ``char``：词表是有限的字符集合，若探针含语料外字符就会 OOV 并被丢弃，
          导致守恒检查**误报失败**。因此从词表自身取字符，并覆盖不同字节长度
          （1 字节 ASCII / 3 字节汉字 / 4 字节扩展区）。
        """
        if self.family != "char":
            return [_CONSERVATION_PROBE]

        vocab = self._tok.get_vocab()
        specials = set(self.meta.special_tokens)
        # ⚠️ 必须连 **added tokens** 一起排除。补词表（pad_vocab）加入的保留 token
        # 不在 meta.special_tokens 里，只排除后者会把 `<|reserved_8|>` 当成
        # 一个「14 字节的字符」拼进自检文本 —— 它会被整体编码成一个 id（字节长 0），
        # 于是守恒检查**误报失败**，而真正的分词逻辑其实没错。
        try:
            added_ids = set(self._tok.get_added_tokens_decoder().keys())
        except Exception:  # 不同版本 API 差异
            added_ids = set()

        by_len: dict[int, str] = {}
        for s, i in vocab.items():
            # 跳过特殊 token（如 <unk>）—— 它不是字符，拼进探针会让它被逐字符切开，
            # 其中的 '<' 'u' 'n' 'k' '>' 未必在词表内，从而 OOV 并触发假的守恒失败。
            if not s or s in specials or i in added_ids:
                continue
            by_len.setdefault(len(s.encode("utf-8")), s)
        picked = [by_len[k] for k in sorted(by_len)]
        if not picked:
            return []
        base = "".join(picked)
        return [base, base * 4]

    def assert_conservation(self, probes: Sequence[str] | None = None) -> None:
        """断言「token 字节数之和 == 原文字节数」。

        这是 BPB 正确性的守门人：任何族相关或实现相关的字节表错误都会在此暴露。
        """
        probes = list(probes) if probes is not None else self.default_probes()
        for text in probes:
            if not text:
                continue
            ids = self.encode(text)
            got = self.total_bytes(ids)
            want = len(text.encode("utf-8"))
            if got != want:
                raise AssertionError(
                    f"[{self.name}] 字节守恒失败：token 字节省 {got} != 原文字节 {want}\n"
                    f"  文本={text[:40]!r}\n"
                    f"  这通常意味着字节表算错了（见本模块 docstring 的 BPB 警告），"
                    f"或语料中出现了词表外字符（OOV）。"
                )

    # ---------------------------------------------------------- 持久化
    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(out / "tokenizer.json"))
        (out / "meta.json").write_text(
            json.dumps(asdict(self.meta), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load(cls, in_dir: str | Path) -> "TokenizerBundle":
        from tokenizers import Tokenizer

        src = Path(in_dir)
        tok = Tokenizer.from_file(str(src / "tokenizer.json"))
        meta = TokenizerMeta(**json.loads((src / "meta.json").read_text(encoding="utf-8")))
        bundle = cls(tok, meta)
        bundle.assert_conservation()
        return bundle

    def __repr__(self) -> str:
        return (
            f"TokenizerBundle(family={self.family!r}, name={self.name!r}, "
            f"vocab_size={self.vocab_size})"
        )


# ---------------------------------------------------------------------------
# 构建
# ---------------------------------------------------------------------------
def _build_char(vocab_text: str, vocab_source: str) -> TokenizerBundle:
    from tokenizers import Tokenizer, models, pre_tokenizers

    chars = sorted(set(vocab_text))
    # ⚠️ 必须用 BPE(merges=[]) 而不是 WordLevel。
    # WordLevel 会把整个 pre-token 当作查表单位；配合 ByteLevel/Split 时，多字符
    # pre-token 查不到就整串变成 <unk>（实测：'清华大学计算机系' 只产出 1 个 token）。
    # BPE 则会把 pre-token 拆到初始字母表再查，merges 为空 ⇒ 恰好每个字符一个 token。
    vocab = {"<unk>": 0}
    vocab.update({c: i + 1 for i, c in enumerate(chars)})
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    # 逐字符切分（(?s). 让 . 也匹配换行）
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=r"(?s).", behavior="isolated")
    meta = TokenizerMeta(
        family="char",
        name="char",
        vocab_size=len(vocab),
        vocab_source=vocab_source,
        trained_on=f"字符集合取自 {vocab_source} 文本；无 merge 规则",
        special_tokens=["<unk>"],
    )
    return TokenizerBundle(tok, meta)


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 的 ``bytes → unicode`` 可逆映射，**按字节值排序**。

    ⚠️ 为什么不能直接用 ``pre_tokenizers.ByteLevel.alphabet()``：那个函数每次调用
    返回的**顺序都是随机的**（实测两次调用集合完全相同、但按字节序对上的个数是
    ``0/256``）—— 它源自 Rust 的 ``HashMap`` 迭代顺序。

    而 ``_build_byte`` 原先写成 ``{ch: i + 1 for i, ch in enumerate(alphabet)}``，
    于是**同一份配置在不同进程里会得到不同的 token id 映射**，同一 run 重跑也不是
    同一个分词器 —— 可复现性直接不成立。这是个静默错误：编码、解码、字节守恒
    全都正常，只是编号在变。

    此处按字节值显式构造，结果与调用次数、进程、平台都无关。
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _build_byte() -> TokenizerBundle:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    # byte -> 映射字符，按字节值排序 ⇒ id 恒为 ``byte + 1``（0 留给 <unk>）
    alphabet = _bytes_to_unicode()
    vocab = {"<unk>": 0}
    vocab.update({ch: b + 1 for b, ch in alphabet.items()})
    # 同样用 BPE(merges=[])：ByteLevel 产出的 pre-token 可能是多字符，
    # WordLevel 会把整串查表而失败。
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    meta = TokenizerMeta(
        family="byte",
        name="byte",
        vocab_size=len(vocab),
        vocab_source="bytes",
        trained_on="无训练；固定 256 字节词表（GPT-2 bytes_to_unicode，按字节序）",
        special_tokens=["<unk>"],
    )
    return TokenizerBundle(tok, meta)


def _build_bpe(
    train_text: str | None,
    vocab_size: int,
    vocab_source: str = "train",
    train_iter: Iterable[str] | None = None,
) -> TokenizerBundle:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<pad>"],
        show_progress=False,
    )

    if train_iter is not None:
        # 大语料路径：Rust 侧流式消费迭代器，Python 侧不拼大字符串
        stream: Iterable[str] = train_iter
    else:
        # 小语料路径：分块喂入，避免一次性物化
        def chunks(text: str, size: int = 1 << 20):
            for i in range(0, len(text), size):
                yield text[i : i + size]

        stream = chunks(train_text or "")

    tok.train_from_iterator(stream, trainer)
    meta = TokenizerMeta(
        family="bpe",
        name=f"bpe-{vocab_size}",
        vocab_size=tok.get_vocab_size(),
        vocab_source=vocab_source,
        trained_on=f"byte-level BPE，merge 规则仅在 {vocab_source} 文本上学习",
        special_tokens=["<pad>"],
    )
    return TokenizerBundle(tok, meta)


def pad_vocab(bundle: TokenizerBundle, target: int) -> TokenizerBundle:
    """把词表补齐到 ``target`` 大小，用**永远不会被编码出来**的保留 token 填充。

    为什么必须做
    ------------
    「等算力协议」要求各分词器在相同 ``steps × batch × seq_len`` 下训练。但词表大小
    直接决定两件事，且两者都随粒度**系统性地**变化：

    1. **总参数量** —— 嵌入层 ``V × d``。L 档下 byte 是 0.20M，bpe-32000 是 24.6M，
       总参数因此跨 **28%**（86.0M → 110.4M）。
    2. **每 token 算力** —— 输出投影是 ``d → V`` 的矩阵乘。``research/flops.py`` 的
       ``train_flops`` 按**非嵌入参数**计算，因而**不含**这一项。实测 L 档
       （12 层 / d=768 / ctx=1024）：

       ============  ========  ==============  =============
       分词器         词表       输出投影/token  实际/token
       ============  ========  ==============  =============
       byte              257          1.2M         624.8M
       bpe-32000      32,000        147.5M         771.0M
       ============  ========  ==============  =============

       差 **23.4%**。

    于是不做处理时「等算力」是**假的**，且偏差方向固定：**词表越大、拿到的算力越多**。
    这会系统性偏袒细粒度分词器 —— 而 BPB 排序正是本研究要比较的东西，结论有被
    算力差造出来的风险，而不是粒度造成的。

    实现方式（**这里是关键**）
    --------------------------
    只把 ``meta.vocab_pad`` 记为 ``target``，模型侧据此把嵌入矩阵开大到 ``target``；
    **分词器对象一个字节都不改**。

    为什么不用 ``add_special_tokens`` 往词表里塞保留 token —— 实测那样会把**整个基础
    词表的 id 重排**（一段 107 个 token 的文本，107 个 id 全部改变）。底层是 Rust 的
    HashMap，顺序不可依赖；一旦 id 映射随实例而变，已落盘的 tokenized 缓存与后来
    加载的分词器就可能对不上，而那是会**静默算错 BPB** 的事故。不动分词器则编码
    结果逐位不变。

    副作用
    ------
    - ``byte_lengths()`` 返回长度为 ``target`` 的表，真实 token 之外的槽位为 0；
      那些 id 永远不会成为目标（分词器不产生它们），万一出现会被字节守恒自检抓到；
    - **编码结果、压缩率、epoch 预算表全部不受影响**；
    - 代价：softmax 分母对所有分词器统一变大。从不作为目标的类别梯度恒为
      ``p_j > 0``，训练中会被单调压低、最终成为惰性单位；这一代价对六个分词器
      **完全相同**，不构成新的混淆；
    - ``meta.name`` 会加上 ``-padNNNNN`` 后缀，使**补过的与没补的产物在磁盘缓存里
      不互相覆盖**（它们是两个不同的实验条件，混用就是复现性事故）。

    Args:
        bundle: 待补齐的分词器。
        target: 目标（模型侧）词表大小；若已达或超过则原样返回。

    Returns:
        原地修改并返回同一个 bundle。
    """
    target = int(target)
    if target > bundle.vocab_size:
        # 模型侧词表要比真实词表大 ⇒ 真的记录这个目标。
        # ⚠️ 反过来（target <= vocab_size）**不能**记：`model_vocab_size` 是
        #    `vocab_pad or vocab_size`，记了 16000 而真实词表是 32000 就会把模型
        #    建小 —— 那是一次静默的等算力协议破坏。
        bundle.meta.vocab_pad = target
        bundle._byte_len = None  # 词表长度变了，字节表缓存必须失效

    # ⚠️ 名字**无条件**带上补齐目标，即使这次什么都没补。
    #
    # 为什么（实测踩过，代价是一次「六个变体全部报 checkpoint 缺失」）：
    #   `stage_tokenize` 的产物**目录名**来自**探针**——它在 `train_text="占位"` 上
    #   现建一个分词器，词表只有几百个 token，所以 target > 探针词表**恒成立**，
    #   名字一定是 `<spec>-pad<target>`。而在真语料上训出来的那个 bundle，自然词表
    #   可能恰好**等于**补齐目标（`bpe-32000` + pad 32000 就是），于是它提前返回、
    #   名字不加后缀。结果：目录叫 `bpe-32000-pad32000`、产物内部的 `meta.name`
    #   叫 `bpe-32000`，任何按 meta.name 找目录的代码（eval_windows / qualitative）
    #   都会去找一个不存在的目录 —— 而它**不报错**，只是安静地说「checkpoint 缺失」。
    #
    # 不变式：**目录名 == manifest 键 == bundle.name**。三者必须同一个来源（探针），
    # 所以这里对齐到探针口径，而不是反过来。
    if not bundle.meta.name.endswith(f"-pad{target}"):
        bundle.meta.name = f"{bundle.meta.name}-pad{target}"
    # ⚠️ TokenizerBundle.__init__ 把 vocab_size / name 从 meta 拷贝成了实例属性，
    # 只改 meta 不生效 —— 两处必须同步，否则参数表与磁盘缓存键都会用旧值。
    bundle.vocab_size = bundle.meta.vocab_size
    bundle.name = bundle.meta.name
    return bundle


def build(
    family: str,
    *,
    train_text: str | None = None,
    train_iter: Iterable[str] | None = None,
    vocab_text: str | None = None,
    vocab_iter: Iterable[str] | None = None,
    vocab_size: int | None = None,
    vocab_pad: int | None = None,
    target_mean_bytes: float | None = None,
    entropy_order: int | None = None,
    entropy_alpha: float | None = None,
    entropy_sample_chars: int | None = None,
    check: bool = True,
) -> TokenizerBundle:
    """构建一个分词器。

    规模提醒：研究规模语料（10–30B token）**不能**作为单个 Python ``str`` 传进来 ——
    中文 str 每字符约 3–4 字节，20B 字符即 60–80 GB。故提供 ``train_iter`` /
    ``vocab_iter`` 接受字符串迭代器（如逐分片读取），由 Rust 侧流式消费。

    Args:
        family: ``char`` / ``byte`` / ``bpe``
        train_text: 学习 merge 规则用的文本（**必须只是训练集**）
        train_iter: 同上，迭代器形式（大语料用这个）
        vocab_text: 字符集合的来源；默认与 ``train_text`` 相同。传整份语料可避免 OOV，
            理由见模块 docstring。
        vocab_iter: 同上的迭代器形式
        vocab_size: 仅 ``bpe`` 需要，如 4000 / 8000 / 16000 / 32000
        check: 是否做字节守恒自检（默认开；关掉只应在调试时）
    """
    if family not in FAMILIES:
        raise ValueError(f"未知 family={family!r}，可选 {FAMILIES}")

    if family == "byte":
        bundle = _build_byte()

    elif family == "char":
        if vocab_iter is not None:
            chars: set[str] = set()
            for chunk in vocab_iter:
                chars.update(chunk)
            source_text, source_label = "".join(sorted(chars)), "full"
        else:
            source_text = vocab_text or train_text
            source_label = "full" if vocab_text else "train"
        if not source_text:
            raise ValueError(
                "char 需要 train_text / train_iter / vocab_text / vocab_iter 之一"
            )
        bundle = _build_char(source_text, source_label)

    elif family == "subchar":
        # 子字符臂：词表 = 语料出现过的所有字 + 它们的 IDS 部件（见 data/subchar.py）。
        # 词表大小**由数据决定**（不像 bpe 那样指定），所以 spec 里不写 vocab_size。
        chars = _collect_chars(train_text, train_iter, vocab_text, vocab_iter)
        if not chars:
            raise ValueError("subchar 需要能拿到语料字符（train_text / train_iter / vocab_iter）")
        bundle = _build_subchar(chars)

    elif family == "entropybpe":
        # 熵动态分块 + 块内 BPE（见 data/entropybpe.py）。词表大小仍由 spec 指定，
        # 额外多一个「粒度」旋钮 target_mean_bytes —— 后者决定每块覆盖多少字节。
        if train_iter is None and not train_text:
            raise ValueError("entropybpe 需要 train_text 或 train_iter")
        if not vocab_size:
            raise ValueError("entropybpe 需要 vocab_size")
        bundle = _build_entropybpe(
            train_text,
            int(vocab_size),
            train_iter=train_iter,
            target_mean_bytes=target_mean_bytes,
            entropy_order=entropy_order,
            entropy_alpha=entropy_alpha,
            entropy_sample_chars=entropy_sample_chars,
        )

    else:  # bpe
        if train_iter is None and not train_text:
            raise ValueError("bpe 需要 train_text 或 train_iter")
        if not vocab_size:
            raise ValueError("bpe 需要 vocab_size")
        bundle = _build_bpe(train_text, int(vocab_size), train_iter=train_iter)

    if vocab_pad:
        # ⚠️ 补齐走 hook：`pad_vocab` 是给 HF 分词器用的，而子字符 bundle 不是 HF 对象。
        #    两者的共同要求是「补出来的 token 必须是 0 字节」—— 非零会撑大 BPB 的分母。
        if hasattr(bundle, "pad_to"):
            bundle.pad_to(int(vocab_pad))
        else:
            pad_vocab(bundle, int(vocab_pad))

    if check:
        bundle.assert_conservation()
    return bundle



def _collect_chars(train_text, train_iter, vocab_text, vocab_iter) -> set[str]:
    """语料/词表文本里出现过的所有字符。

    与 char 分词器同一套口径：优先用 vocab_iter（全量语料），退回 vocab_text / train_text。
    """
    src = vocab_iter if vocab_iter is not None else None
    if src is not None:
        chars: set[str] = set()
        for chunk in src:
            chars.update(chunk)
        return chars
    text = vocab_text or train_text
    if text:
        return set(text)
    if train_iter is not None:
        chars = set()
        for chunk in train_iter:
            chars.update(chunk)
        return chars
    return set()


def _build_subchar(chars: set[str], name: str = "subchar"):
    """构建子字符 bundle（实现见 :mod:`data.subchar`）。"""
    from data.subchar import SubCharBundle, SubCharCodec

    return SubCharBundle(SubCharCodec.load(), chars, name=name)


def _build_entropybpe(
    train_text: str | None,
    vocab_size: int,
    *,
    train_iter=None,
    target_mean_bytes=None,
    entropy_order=None,
    entropy_alpha=None,
    entropy_sample_chars=None,
):
    """构建熵动态分块 + BPE 的 bundle（实现见 :mod:`data.entropybpe`）。

    只在 ``None`` 时用下游模块的默认值 —— 把默认值抄一份到这里，就会出现两处「4.0」，
    而配置表里写的是哪一个将无法从产物反推。
    """
    from data import entropybpe as eb

    kwargs = {
        "vocab_size": int(vocab_size),
        "train_text": train_text,
        "train_iter": train_iter,
        "target_mean_bytes": eb.DEFAULT_TARGET_MEAN_BYTES if target_mean_bytes is None
        else float(target_mean_bytes),
        "entropy_order": eb.DEFAULT_ENTROPY_ORDER if entropy_order is None
        else int(entropy_order),
        "entropy_alpha": eb.DEFAULT_ENTROPY_ALPHA if entropy_alpha is None
        else float(entropy_alpha),
        "entropy_sample_chars": eb.DEFAULT_ENTROPY_SAMPLE_CHARS
        if entropy_sample_chars is None
        else int(entropy_sample_chars),
    }
    return eb.build_entropybpe(**kwargs)



def load_bundle(in_dir):
    """按产物类型加载分词器。

    ``subchar`` 产物带 ``subchar.json``：它不是 HF 分词器（编码/解码/记账都自己实现），
    用基类加载会先缺 ``meta.json``、再被判「字节不守恒」（基类按 token 字符串算字节，
    而部件是私有区编码的 0 字节 token）。所以这里显式分派 —— 让「加载」这件事只有
    一个入口，避免每个调用点各自猜。
    """
    from pathlib import Path      # 本模块顶层没 import pathlib（只用 Path 的地方各自 import）

    d = Path(in_dir)
    if (d / "subchar.json").is_file():
        from data.subchar import SubCharBundle

        return SubCharBundle.load(d)
    if (d / "entropybpe.json").is_file():
        from data.entropybpe import EntropyBpeBundle

        return EntropyBpeBundle.load(d)
    return TokenizerBundle.load(d)


def parse_spec(spec: dict | str) -> dict:
    """把 ``data.tokenizer`` 的描述解析成 ``{"family": ..., "vocab_size": ...}``。

    支持 ``"char"``、``"byte"``、``"bpe-16000"``、``"entropybpe-16000"``，或
    ``{"family": "bpe", "vocab_size": 16000}``。``entropybpe`` 额外接受
    ``target_mean_bytes`` / ``entropy_order`` / ``entropy_alpha`` /
    ``entropy_sample_chars``（见 :mod:`data.entropybpe`）。

    为什么单独成函数（而不是留在 ``build_from_spec`` 里）
    ----------------------------------------------------
    因为「CI 校验配置合法」与「运行时真的能建出分词器」必须是**同一套语法**。
    若各写一份，两份语法会各自演化：测试说配置没问题，而训练在烧掉 140 卡时
    之后才发现 ``bpe-1600O``（字母 O）解析不了。校验的唯一价值是提前失败，
    而提前失败的前提是它走的是**真正会跑的那条代码路径**。
    """
    if isinstance(spec, str):
        if spec in ("char", "byte", "subchar"):
            spec = {"family": spec}
        elif spec.startswith("entropybpe-"):
            spec = {"family": "entropybpe", "vocab_size": int(spec.split("-", 1)[1])}
        elif spec.startswith("bpe-"):
            spec = {"family": "bpe", "vocab_size": int(spec.split("-", 1)[1])}
        else:
            raise ValueError(f"无法解析 tokenizer 描述: {spec!r}")
    elif not isinstance(spec, dict):
        raise ValueError(f"无法解析 tokenizer 描述: {spec!r}")

    family = spec.get("family")
    if family not in FAMILIES:
        raise ValueError(f"未知 family={family!r}，可选 {FAMILIES}")

    vocab_size = spec.get("vocab_size")
    if family in ("bpe", "entropybpe"):
        if not vocab_size:
            raise ValueError(f"{family} 需要 vocab_size，收到 {spec!r}")
        vocab_size = int(vocab_size)
        if vocab_size <= 256:
            raise ValueError(
                f"{family} 的 vocab_size 必须 > 256（256 个字节是词表下界），收到 {vocab_size}"
            )
    out = {"family": family, "vocab_size": vocab_size}
    if family == "entropybpe":
        for key in ("target_mean_bytes", "entropy_order", "entropy_alpha",
                    "entropy_sample_chars"):
            if spec.get(key) is not None:
                out[key] = spec[key]
    return out


def build_from_spec(
    spec: dict | str,
    *,
    train_text: str | None = None,
    train_iter: Iterable[str] | None = None,
    vocab_text: str | None = None,
    vocab_iter: Iterable[str] | None = None,
    vocab_pad: int | None = None,
    check: bool = True,
) -> TokenizerBundle:
    """按 sweep 配置里的 ``data.tokenizer`` 描述构建。语法见 :func:`parse_spec`。

    ``vocab_pad`` 见 :func:`pad_vocab` —— 让「等算力协议」成立的必需步骤。
    """
    spec = parse_spec(spec)
    return build(
        spec["family"],
        train_text=train_text,
        train_iter=train_iter,
        vocab_text=vocab_text,
        vocab_iter=vocab_iter,
        vocab_size=spec.get("vocab_size"),
        vocab_pad=vocab_pad,
        target_mean_bytes=spec.get("target_mean_bytes"),
        entropy_order=spec.get("entropy_order"),
        entropy_alpha=spec.get("entropy_alpha"),
        entropy_sample_chars=spec.get("entropy_sample_chars"),
        check=check,
    )
