"""子字符编码：把汉字拆成部件单元，并且**严格可逆**。

为什么需要单独一个模块
----------------------
IDS 分解（`data/decomposition.py`）不是单射：多个字可以共用同一串部件。
而本项目的管线要求 ``decode(encode(x)) == x``（往返）、以及「每个 token 的字节数
之和 = 原文 UTF-8 字节数」（BPB 的分母）。这两条逼出一个必须显式设计的东西：
**歧义怎么消**。

规则（两条，都可测）
--------------------
1. 若某字的部件序列在整个字表里**独一无二**，就只发部件；
2. 若**有歧义**，部件之后**再发一个「字本身」单元**当消歧符。

于是解码是确定性的：从某位置开始匹配表里**最长的**部件序列；若该序列是歧义的，
就多读一个单元（那必定是消歧符）；否则直接得到那个字；匹配不上就说明这个单元
本身就是个不可拆的字。

为什么值得这么麻烦：实测语料 12,996 个不同字里，被拆开的有 83.7%，
而**歧义只有 1.2%** —— 消歧符的代价几乎为零，换来的是严格可逆。
（对比：Unihan 的 (部首,残余笔画) 歧义率 91.5%，那条路根本走不通。）
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from functools import lru_cache
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from data.decomposition import DEFAULT_IDS_TABLE  # noqa: E402


class SubCharCodec:
    """字 ⇄ 部件单元的**可逆**编解码。"""

    def __init__(self, units: dict[str, tuple[str, ...]]):
        self.units = dict(units)
        groups: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for c, u in self.units.items():
            groups[u].append(c)
        self.groups = groups
        self.atomic = {c for c, u in self.units.items() if len(u) < 2}
        tup_set = {u for u in groups if len(u) > 1}

        # 「安全可拆」= 所有发射序列（**包括原子字的单单元**）构成一个前缀码。
        #
        # ⚠️ 这里被咬了三次，第三次才对。记下来，因为每次的失败形态都不同：
        #   v1 只查「序列唯一」→ 逐字往返全对、20000 字也过，**111298 字才炸**
        #      （`会` 解成 `郐`）：逐字测试对这类边界错**永久失明**。
        #   v2 加「不是别的前缀」+「首单元不是不可拆字」→ 20000 字仍炸（`入` 解成 `內`）：
        #      我在枚举特例，而特例枚举不完。
        #   v3 改成「只对元组做前缀码」→ 覆盖率升到 82.9%，但 20000 字就炸 ——
        #      漏了**原子字自己就是一个长度 1 的词**，它照样是别人元组的前缀。
        #   v4（现在）：把**原子字也当成词**放进前缀码，且「哪些字是原子」本身就是
        #      由接受结果决定的 → 迭代到不动点。先只接受以笔画开头的元组，
        #      于是更多字变成可拆；下一轮它们的元组又能被接受……单调收敛。
        # 落选的字**整个字保持原子**，代价由 stats() 报出来。
        safe: dict[str, tuple[str, ...]] = {}
        unique_tuples = {u: groups[u][0] for u in groups
                         if len(u) > 1 and len(groups[u]) == 1}
        for _ in range(4):
            atomic = {c for c in self.units if c not in safe}
            accepted: dict[str, tuple[str, ...]] = {}
            seen: set[tuple[str, ...]] = set()
            # ⚠️ 前缀检查必须**按首单元分桶**：a 是 b 的前缀 ⇒ a[0] == b[0]。
            #    第一版对每个候选扫全部已接受词，实测构造一次要 76 秒 —— 而
            #    分词器每次编码都要构造一次，语料级分词直接不可行。
            #    它只是「慢」，不像有 bug，所以很容易被当成「这活儿本来就重」。
            buckets: dict[str, set[tuple[str, ...]]] = {}
            for u in sorted(unique_tuples, key=len):
                if u[0] in atomic:              # 首单元会被当成独立的字
                    continue
                bucket = buckets.setdefault(u[0], set())
                if any(u[:len(v)] == v for v in bucket):
                    continue                    # 已有更短的词是它的前缀
                if any(v[:len(u)] == u for v in bucket):
                    continue                    # 它自己成了别人（更短）的前缀
                bucket.add(u)
                accepted[unique_tuples[u]] = u
            if accepted == safe:
                break
            safe = accepted
        self.safe = safe
        # 有歧义的字（与其他字共用同一串部件）—— 报告里要报这个数，
        # 它解释了「为什么这些字没有被拆开」。
        self.ambiguous = {c for u, cs in groups.items() if len(u) > 1 and len(cs) > 1
                         for c in cs}

        # 匹配用的索引：按首单元分桶，桶内按长度降序（贪心优先最长匹配）。
        # 线性扫描第一版在 12,914 条序列上把 278 KB 的文本跑**超时**了。
        self._by_first: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for u in set(self.safe.values()):
            self._by_first[u[0]].append(u)
        for lst in self._by_first.values():
            lst.sort(key=len, reverse=True)

    # ---------------------------------------------------------------- 构造
    @classmethod
    @lru_cache(maxsize=4)
    def load(cls, path: pathlib.Path = DEFAULT_IDS_TABLE) -> "SubCharCodec":
        if not path.is_file():
            raise FileNotFoundError(
                f"没有分解表 {path}。生成：\n"
                f"  python -m data.decomposition build --source ids "
                f"--corpus corpus/wiki-330m --max-depth 1"
            )
        units: dict[str, tuple[str, ...]] = {}
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip() or raw.startswith("#") or raw.startswith("char\t"):
                continue
            cells = raw.split("\t")
            if len(cells) < 2:
                continue
            units[cells[0]] = tuple(cells[1].split())
        return cls(units)

    @classmethod
    def from_pairs(cls, chars_units: dict[str, str]) -> "SubCharCodec":
        """测试用：``{字: "部件 部件"}``。"""
        return cls({c: tuple(u.split()) for c, u in chars_units.items()})

    # ---------------------------------------------------------------- 编码
    def encode(self, text: str) -> list[str]:
        out: list[str] = []
        for ch in text:
            u = self.safe.get(ch)
            if u is None:
                out.append(ch)                     # 不可拆 / 不安全：整体原子
                continue
            out.extend(u)
        return out

    def decode(self, units: list[str]) -> str:
        out: list[str] = []
        i = 0
        n = len(units)
        while i < n:
            matched = None
            for tup in self._by_first.get(units[i], ()):   # 桶内已按长度降序
                if tuple(units[i:i + len(tup)]) == tup:
                    matched = tup
                    break
            if matched is None:
                out.append(units[i])               # 原子单元：就是它自己
                i += 1
                continue
            out.append(self.groups[matched][0])    # safe 保证唯一
            i += len(matched)
        return "".join(out)

    # ---------------------------------------------------------------- 统计
    def stats(self) -> dict:
        decomposed = len(self.safe)      # 「真能拆」以 safe 为准，不是「表里有分解」
        return {
            "chars": len(self.units),
            "decomposed": decomposed,
            "decomposed_share": decomposed / max(1, len(self.units)),
            "ambiguous": len(self.ambiguous),
            "ambiguous_share": len(self.ambiguous) / max(1, len(self.units)),
            "mean_units": sum(len(u) for u in self.units.values())
            / max(1, len(self.units)),
        }

    def atomic_emitted(self) -> set[str]:
        """会被**原子发射**（整个字作为一个单元）的字集合。"""
        return set(self.units) - set(self.safe)

    def alphabet(self) -> list[str]:
        """BPE 的初始字母表：所有出现过的单元 + 所有字（字要能作为合并结果存在）。"""
        units = {u for u, _ in self.groups.items() for u in u}
        return sorted(units | set(self.units))



# ---------------------------------------------------------------------------
# 单元级 tokenizer：**总是以「字本身」收尾**，于是字节记账可以做成静态表
# ---------------------------------------------------------------------------
#: 部件用**私有区前缀**标记，与「字本身」区分开。
#:
#: 为什么非要区分：BPB 的分母要求「每个 token 的字节数之和 = 原文 UTF-8 字节数」，
#: 而 ``byte_lengths()`` 是一张**按 token id 索引的静态表** —— 它无法表达
#: 「同一个字符串在这里是部件（0 字节）、在那里是字（3 字节）」。（``又`` 既是
#: ``汉`` 的部件、又是一个独立的字，共用同一个 id，静态表必然算错。）
#: 给部件加一个私有区前缀，两者成为不同字符串 → 各自的字节数可以定死：
#: 部件 0 字节、字 = 它自己的 UTF-8 字节数。于是 Σ 严格守恒。
#:
#: ⚠️ 前一版走「部件序列 + 前缀码、不加终止符」，可逆但**记账做不到**（归属依赖
#: 位置，写不成静态表）。加终止符之后可逆性变成平凡事实（每个字都以自己收尾），
#: 代价是每个字多 1 个 token。
PUA = "\ue000"


class SubCharTokenizer:
    """子字符 tokenizer：``部件… + 字``，字节记账**精确**。"""

    def __init__(self, codec: SubCharCodec, chars: set[str] | None = None):
        # ⚠️ `chars` 是**语料里出现过的所有字**，不是「有分解的字」。少了它，
        #    表外字符（ASCII、标点、罕见字）会全部落进 <unk>，decode 时被跳过 ——
        #    往返就断了，而且只在**全文本**上才暴露（单字测试仍是绿的）。
        self._codec = None
        self.codec = codec
        self.chars = set(chars) if chars is not None else set(codec.units)
        toks: set[str] = set(self.chars)
        for c, u in codec.units.items():
            toks.add(c)                                  # 终止符（字本身）
            if len(u) > 1:
                toks.update(PUA + x for x in u)          # 部件（带私有区前缀）
        self.itos = ["<unk>"] + sorted(toks)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        # 字节表：部件 0、字 = 自身 UTF-8 字节数、<unk> 0。
        self._bytes = [0 if (t == "<unk>" or t.startswith(PUA))
                       else len(t.encode("utf-8")) for t in self.itos]

    @property
    def codec(self) -> "SubCharCodec":
        """分解表（IDS）。**按需加载**。

        ``SubCharBundle.load()`` 只拿到 itos，拿不到分解表 —— 而「加载出来的分词器
        不能编码」是个陷阱：实测被管线测试抓到过（``AttributeError: 'NoneType' object
        has no attribute 'units'``，报错位置在 encode 里，看起来像分词表坏了）。
        分解表是仓库里自带的数据文件，加载只要 ~1.9s，且只解码/记账的调用方
        （评测、分析脚本）一次都用不到它，所以做成惰性。
        """
        if self._codec is None:
            self._codec = SubCharCodec.load()
        return self._codec

    @codec.setter
    def codec(self, value) -> None:
        self._codec = value

    @property
    def vocab_size(self) -> int:
        return len(self.itos)
    def byte_lengths(self) -> list[int]:
        return list(self._bytes)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for ch in text:
            if ch not in self.stoi:
                # 词表外字符：**显式报错**，不要静默退化成 <unk>（那会让 BPB 的
                # 分子算在别的文本上，而报告里看不出任何异常）。
                raise KeyError(
                    f"字符 {ch!r} 不在词表里 —— 词表必须覆盖语料出现过的所有字符"
                    f"（见 corpus_chars / data.decomposition）"
                )
            u = self.codec.units.get(ch)
            if u is not None and len(u) > 1:
                out.extend(self.stoi[PUA + x] for x in u)
            out.append(self.stoi[ch])                    # 终止符 = 字本身
        return out

    def decode(self, ids) -> str:
        out: list[str] = []
        for i in ids:
            t = self.itos[i]
            if t == "<unk>" or t.startswith(PUA):
                continue                                 # 部件不产出文本
            out.append(t)                                # 字 = 它自己
        return "".join(out)

    def total_bytes(self, ids) -> int:
        return sum(self._bytes[i] for i in ids)

    def assert_conservation(self, text: str) -> None:
        """往返 + 字节守恒，一次查两条（管线里的硬约束）。"""
        ids = self.encode(text)
        if self.decode(ids) != text:
            raise AssertionError("往返不一致")
        got, want = self.total_bytes(ids), len(text.encode("utf-8"))
        if got != want:
            raise AssertionError(f"字节不守恒：token 侧 {got} ≠ 原文 {want}")

    def stats(self) -> dict:
        st = self.codec.stats()
        n = max(1, len(self.codec.units))
        decomposed = sum(1 for u in self.codec.units.values() if len(u) > 1)
        st.update({
            "vocab_size": self.vocab_size,
            "decomposable_chars": decomposed,
            "decomposable_share": decomposed / n,
            "chars_covered": len(self.chars),
            # 平均每个字发射多少 token（部件 + 1 个终止符）
            "tokens_per_char": 1 + sum(len(u) for u in self.codec.units.values()
                                       if len(u) > 1) / n,
        })
        return st



# ---------------------------------------------------------------------------
# 落盘 / 载入 / 词表补齐 —— 管线要的是这一层，不是 encode/decode
# ---------------------------------------------------------------------------
class SubCharBundle:
    """子字符分词的产物层：可存可载，接口与 `data.tokenizers.TokenizerBundle` 对齐。

    ⚠️ 为什么必须能**从落盘产物单独还原**：管线的分词产物（`tokenized-*/…`）
    会在另一次运行里被加载，那时只有 `tokenizer/` 目录里那两个文件，
    没有原语料、也没有分解表以外的东西。所以：
      * `itos`（词表）与 PUA 标记必须写进产物；
      * 字节表由 `itos` **现算**（部件 0 字节、字 = 自身 UTF-8 字节数），
        不依赖任何外部文件 —— 否则换个机器加载就会错，而且错得没有提示。
    """

    VERSION = 1
    META_NAME = "subchar.json"
    TOK_NAME = "tokens.txt"

    def __init__(self, codec: SubCharCodec, chars: set[str], name: str = "subchar"):
        self._tk = SubCharTokenizer(codec, chars)
        self.name = name
        # 下游（pipeline / runner）会读 `.family` 决定分支，缺了会 AttributeError，
        # 而报错位置在 stage_tokenize 里，看起来像分词逻辑坏了。
        self.family = "subchar"
        #: 补齐前**真实**词表大小（编码真正会用到的 token 数）。
        #: 与 ``model_vocab_size`` 分开的理由见 `vocab_size` 的注释。
        self._real_vocab_size = self._tk.vocab_size
        self._pad_target = 0

    # ---- 只读属性 -------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        """**真实**词表大小（不含补齐用的 ``<pad-i>``）。

        ⚠️ 补齐前这里返回的是补齐**后**的大小，于是基线表里 subchar 报 32,000 而
        char 报 23,316 —— 看起来像「subchar 的词表是 char 的两倍」，而实际上两者的
        **模型侧**词表都是 32,000（等算力协议要求如此）。真实词表是有意义的描述量
        （它决定压缩能力），模型侧词表是实验条件，两者必须分开报，且与 char/bpe
        用同一套口径（基类 ``pad_vocab`` 就从不改 ``vocab_size``）。
        """
        return self._real_vocab_size

    @property
    def model_vocab_size(self) -> int:
        """模型侧词表大小 = 补齐后的词表（``>= vocab_size``）。

        下游（runner 的整段载入路径）会读它来建模型 —— 缺了会在取语料那一步
        AttributeError，而那看起来像语料的问题。
        """
        return len(self._tk.itos)

    @property
    def meta(self):
        """与 HF 产物同形的元信息（下游用 ``asdict(bundle.meta)`` 写进产物）。

        延迟 import：`data.tokenizers` 会在 build 时 import 本模块，顶层互相 import
        会成环。
        """
        from data.tokenizers import TokenizerMeta

        return TokenizerMeta(family="subchar", name=self.name,
                             vocab_size=self.vocab_size, vocab_source="corpus",
                             trained_on="IDS 部件表 + 语料字符清单",
                             special_tokens=["<unk>"],
                             # 与基类 pad_vocab 同一套语义：补齐只改**模型侧**词表，
                             # 真实词表与真实编码逐位不变。
                             vocab_pad=self._pad_target)

    @property
    def itos(self) -> list[str]:
        return self._tk.itos

    def byte_lengths(self):
        import torch

        return torch.tensor(self._tk.byte_lengths(), dtype=torch.long)

    def bytes_for(self, ids):
        return self.byte_lengths()[list(ids)]

    def total_bytes(self, ids) -> int:
        return self._tk.total_bytes(ids)

    # ---- 编解码 ---------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        return self._tk.encode(text)

    def decode(self, ids) -> str:
        return self._tk.decode(ids)

    def assert_conservation(self, text: str | None = None) -> None:
        """往返 + 字节守恒。

        ``text=None`` 时在**自己的词表**里取样检查 —— 因为管线的 `build(check=True)`
        调用的就是无参版本（基类如此），而基类的固定探针串未必在本 bundle 的词表里
        （词表由语料决定）。用词表取样既保证在词表内，也仍然验证了记账逻辑
        （部件 0 字节 + 字带自身字节数）。
        """
        self._tk.assert_conservation(text if text is not None else self._sample_text())

    def _sample_text(self) -> str:
        chars = [x for x in self.itos
                 if not x.startswith(PUA) and x != "<unk>" and not x.startswith("<pad-")]
        step = max(1, len(chars) // 300)
        return "".join(chars[::step][:300])

    # ---- 词表补齐（等算力协议：模型侧词表对齐）---------------------------
    def pad_to(self, target: int) -> None:
        """补到 ``target`` 个 token：新增的 pad **都是 0 字节**。

        0 字节很关键：pad 永远不会被真实文本选中，若给它非零字节数，
        BPB 的分母就会被凭空撑大（而分母错了，结论就没了）。

        ⚠️ 补齐**不改** ``vocab_size``（真实词表）—— 见 :attr:`vocab_size` 的注释：
        基线表里四个臂的真实词表与模型侧词表必须分开报，且与 char/bpe 口径一致。
        """
        if target <= self.model_vocab_size:
            return
        need = target - self.model_vocab_size
        for i in range(need):
            tok = f"<pad-{i}>"
            self._tk.stoi[tok] = len(self._tk.itos)
            self._tk.itos.append(tok)
            self._tk._bytes.append(0)
        self._pad_target = int(target)
        self.name = f"{self.name}-pad{target}"

    # ---- 落盘 -----------------------------------------------------------
    def save(self, out_dir) -> pathlib.Path:
        out = pathlib.Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        # meta.json：与 HF 产物同名同形。下游有代码直接读它（分词器名/词表大小），
        # 缺了会在「加载产物」那一步炸，而症状看起来像产物不完整。
        (out / "meta.json").write_text(json.dumps({
            "family": "subchar", "name": self.name, "vocab_size": self.vocab_size,
            "vocab_source": "corpus", "trained_on": "IDS 部件表 + 语料字符清单",
            "special_tokens": ["<unk>"], "pua": PUA,
            # 模型侧词表单独写一份：下游读 meta.json 时不该去猜 pad 加了多少
            "model_vocab_size": self.model_vocab_size, "vocab_pad": self._pad_target,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        # ⚠️ 不能用 "\n".join 存词表：语料里有换行符，它**本身就是词表里的一个 token**，
        #    拼接后会被切出多一项（实测 32,000 → 32,001），于是所有 id 错位 ——
        #    解码与字节记账同时错，而且载入时不会报任何错。
        (out / self.TOK_NAME).write_text(json.dumps(self.itos, ensure_ascii=False),
                                         encoding="utf-8")
        (out / self.META_NAME).write_text(
            json.dumps({"version": self.VERSION, "name": self.name,
                        "vocab_size": self.vocab_size,
                        "vocab_pad": self._pad_target, "pua": PUA},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # 兼容文件：下游（pipeline / runner）用「tokenizer.json 是否存在」判断
        # 产物是否完整，所以这里必须放一个**真的能被 tokenizers 读起来**的文件。
        # 注意它只是占位：编码/解码/记账全部走本类的方法，不经过 HF。
        from tokenizers import Tokenizer, models

        tok = Tokenizer(models.WordLevel(vocab={t: i for i, t in enumerate(self.itos)},
                                         unk_token="<unk>"))
        tok.save(str(out / "tokenizer.json"))
        return out

    @classmethod
    def load(cls, in_dir) -> "SubCharBundle":
        src = pathlib.Path(in_dir)
        meta = json.loads((src / cls.META_NAME).read_text(encoding="utf-8"))
        if meta.get("pua") != PUA:
            raise ValueError(
                f"产物的私有区标记是 {meta.get('pua')!r}，与当前代码的 {PUA!r} 不一致 —— "
                f"改了标记就必须重跑分词，否则部件会被当成正文"
            )
        itos = json.loads((src / cls.TOK_NAME).read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj.name = meta["name"]
        obj.family = meta.get("family", "subchar")
        tk = SubCharTokenizer.__new__(SubCharTokenizer)
        tk.itos = itos
        tk.stoi = {t: i for i, t in enumerate(itos)}
        tk._bytes = [0 if (t == "<unk>" or t.startswith(PUA))
                     else len(t.encode("utf-8")) for t in itos]
        tk.codec = None      # 惰性：真的需要编码时才去加载分解表（见 codec 属性）
        tk.chars = set()
        obj._tk = tk
        # 真实词表 = 去掉补齐段。两份产物口径要分清：
        #   * 新产物：``vocab_size`` 就是真实词表，``vocab_pad`` 是模型侧目标；
        #   * 老产物（补丁前）：``vocab_size`` 是**补齐后**的值、没有 ``vocab_pad``，
        #     于是按 token 名字数出补齐段并反推 —— 老产物在磁盘上（L 档的语料缓存
        #     就是），不兼容的话报出来的 vocab_size 会把补齐段算进去，基线表就骗人。
        if "vocab_pad" in meta:
            obj._real_vocab_size = int(meta["vocab_size"])
            obj._pad_target = int(meta.get("vocab_pad") or 0)
        else:
            pads = sum(1 for t in itos if t.startswith("<pad-"))
            obj._real_vocab_size = len(itos) - pads
            obj._pad_target = len(itos) if pads else 0
        return obj


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="子字符编码（IDS 部件，可逆）")
    p.add_argument("--table", default=str(DEFAULT_IDS_TABLE))
    p.add_argument("--text", default="汉字组合性：清华大学计算机系。")
    p.add_argument("--roundtrip", default=None, help="对这个文件做往返校验")
    args = p.parse_args()

    codec = SubCharCodec.load(pathlib.Path(args.table))
    st = codec.stats()
    print(f"  字表 {st['chars']:,}；可拆 {st['decomposed']:,}"
          f"（{st['decomposed_share']:.1%}）；歧义 {st['ambiguous']:,}"
          f"（{st['ambiguous_share']:.1%}）；平均 {st['mean_units']:.2f} 单元/字")
    print(f"  字母表 {len(codec.alphabet()):,} 个单元")

    u = codec.encode(args.text)
    print(f"  例：{args.text}")
    print(f"      → {u}")
    print(f"      → {codec.decode(u)!r}（往返 {'一致' if codec.decode(u) == args.text else '不一致！'}）")

    if args.roundtrip:
        text = pathlib.Path(args.roundtrip).read_text(encoding="utf-8", errors="ignore")
        bad = [(i, c) for i, c in enumerate(text)
               if codec.decode(codec.encode(c)) != c]
        print(f"  往返校验 {len(text):,} 字：不符 {len(bad)} 个"
              f"{'，例：' + repr(bad[:5]) if bad else ' ✓'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
