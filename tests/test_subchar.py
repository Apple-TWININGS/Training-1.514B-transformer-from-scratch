"""``data/subchar.py`` 的守卫：**可逆性**。

这个模块存在的唯一理由是「分解不是单射，但本项目的管线要求可逆」。所以测试的核心
不是「能拆开」，而是「拆开后一定解得回来」—— 而且必须在**长文本**上测。

⚠️ 这条教训值得写在这里：编码规则我改了四版，前三版**逐字往返全部通过**，
失败只在长文本上出现（v1 要到 111,298 字才炸）。逐字测试对「跨字边界错配」
这类 bug 是**永久失明**的：每个字单独编码都没有歧义，错配发生在相邻字之间。
所以下面的 ``test_roundtrip_on_a_long_text`` 是这一组里最重要的一条。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.subchar import SubCharCodec  # noqa: E402

TABLE = PROJECT / "data" / "decomposition-ids.tsv"


@pytest.fixture(scope="module")
def codec() -> SubCharCodec:
    if not TABLE.is_file():
        pytest.skip(f"没有派生表 {TABLE}")
    return SubCharCodec.load()


# ---------------------------------------------------------------------------
# 1. 可逆性（核心）
# ---------------------------------------------------------------------------
def test_roundtrip_on_a_long_text(codec, ):
    """长文本往返 —— 前三版编码规则都是**只在这里**失败的。"""
    text = (PROJECT / "docs/reports/training_data.txt").read_text(encoding="utf-8", errors="ignore")
    seg = text[:60_000]
    assert len(seg) > 50_000, "样本太短，测不出跨字边界错配"
    assert codec.decode(codec.encode(seg)) == seg


def test_roundtrip_on_the_two_pairs_that_broke_it(codec):
    """两个真实翻车点，逐个钉住。

    * ``会`` 曾被解成 ``郐``（v1，111,298 字处）；
    * ``入`` 曾被解成 ``內``（v2，20,000 字处）。
    它们的上下文取自当时失败的原文。
    """
    for s in ("的丢包不会阻塞其", "器频繁写入同一缓"):
        assert codec.decode(codec.encode(s)) == s, s


def test_roundtrip_is_exact_on_every_single_character(codec):
    """逐字往返也必须成立（虽然它**不足以**证明可逆，仍是必要条件）。"""
    bad = [c for c in codec.units if codec.decode(codec.encode(c)) != c]
    assert not bad, f"{len(bad)} 个字往返不符，例：{bad[:6]}"


def test_non_cjk_passes_through(codec):
    """ASCII、标点、空白原样通过（它们没有分解）。"""
    s = "Hello, 世界! 2024-10-03\n\t混合 ASCII 与中文。"
    assert codec.decode(codec.encode(s)) == s


# ---------------------------------------------------------------------------
# 2. 前缀码不变量（可逆性的**构造性**保证，不是事实验证）
# ---------------------------------------------------------------------------
def test_emissions_form_a_prefix_code(codec):
    """所有发射序列两两不为前缀 —— 这是「贪心最长匹配唯一」的充分条件。

    它比往返测试更强：往返只能在给定语料上抽查，而这条不变量一旦成立，
    可逆性对**任何**文本都成立。
    """
    words = set(codec.safe.values()) | {(c,) for c in codec.atomic_emitted()}
    words = sorted(words, key=len)
    for i, a in enumerate(words):
        for b in words[i + 1:]:
            if len(b) >= len(a) and b[:len(a)] == a:
                raise AssertionError(
                    f"发射序列不是前缀码：{a} 是 {b} 的前缀 —— 长文本往返迟早会炸"
                )


def test_unsafe_characters_stay_atomic(codec):
    """有歧义/会被错配的字必须**整体原子**，而不是发出有歧义的部件。"""
    for c, u in codec.units.items():
        if len(u) < 2:
            continue
        if c in codec.safe:
            continue
        assert codec.encode(c) == [c], (
            f"{c} 不在 safe 里，却被拆成了 {codec.encode(c)} —— 它会破坏可逆性"
        )


def test_safe_share_is_reported_and_nonzero(codec):
    """覆盖率要报出来，且不能退化到 0（否则这个臂名不副实）。"""
    st = codec.stats()
    assert st["decomposed"] > 0
    assert 0.0 < st["decomposed_share"] < 1.0, st
    # 记录在案的取舍：为了 100% 可逆，可拆字从 82.9% 降到约 57%。
    # 低于 40% 说明构造过严了，值得回看 —— 所以给个下限而不是精确值。
    assert st["decomposed_share"] > 0.40, st


# ---------------------------------------------------------------------------
# 3. 小规模合成用例（不依赖大表，把规则本身钉住）
# ---------------------------------------------------------------------------
def test_synthetic_ambiguity_becomes_atomic():
    """合成用例：两个字共用同一串部件 → 两个都保持原子（不拼、不消歧）。"""
    codec = SubCharCodec.from_pairs({"甲": "X Y", "乙": "X Y", "丙": "P Q"})
    assert codec.encode("甲") == ["甲"]
    assert codec.encode("乙") == ["乙"]
    assert codec.encode("丙") == ["P", "Q"]
    assert codec.decode(codec.encode("甲乙丙")) == "甲乙丙"


def test_synthetic_prefix_conflict_resolves_to_atomic():
    """合成用例：短序列是长序列的前缀 → 短的那个字必须退成原子。

    否则贪心最长匹配会把两个字的边界吃错（这正是 v1/v2 的失败机制）。
    """
    codec = SubCharCodec.from_pairs({"短": "A B", "长": "A B C"})
    # 「短」的序列是「长」的前缀 —— 两者不能同时是可拆的
    assert not (("短" in codec.safe) and ("长" in codec.safe)), codec.safe
    s = "短长"
    assert codec.decode(codec.encode(s)) == s


# ---------------------------------------------------------------------------
# 4. 单元级 tokenizer：字节记账必须**精确**
# ---------------------------------------------------------------------------
def test_tokenizer_conserves_bytes_on_a_long_text(codec):
    """BPB 的分母 = token 侧字节数之和，它必须**严格等于**原文 UTF-8 字节数。

    这条是整套记账法的验收条件。做法：部件用私有区前缀发成 0 字节的 token，
    每个字本身作为**终止符**发出、带上它自己的字节数 —— 于是 Σ 恒等于原文。
    """
    from data.subchar import SubCharTokenizer

    text = (PROJECT / "docs/reports/training_data.txt").read_text(encoding="utf-8", errors="ignore")
    tk = SubCharTokenizer(codec, set(text))
    got = tk.total_bytes(tk.encode(text))
    want = len(text.encode("utf-8"))
    assert got == want, f"字节不守恒：{got:,} ≠ {want:,}"
    assert tk.decode(tk.encode(text)) == text


def test_components_cost_zero_bytes_and_characters_carry_their_bytes(codec):
    """部件 0 字节、字 = 自己的字节数。否则同一段文本会被记两次字节。"""
    from data.subchar import PUA, SubCharTokenizer

    tk = SubCharTokenizer(codec, set("汉"))
    ids = tk.encode("汉")
    kinds = [tk.itos[i] for i in ids]
    assert any(k.startswith(PUA) for k in kinds), f"没有发出部件：{kinds}"
    assert kinds[-1] == "汉", f"最后一个 token 必须是字本身（终止符）：{kinds}"
    assert tk.total_bytes([tk.stoi[PUA + "氵"]]) == 0
    assert tk.total_bytes([tk.stoi["汉"]]) == len("汉".encode("utf-8"))


def test_out_of_vocabulary_character_is_an_error_not_unk(codec):
    """词表外字符必须**报错**。

    静默退化成 <unk> 的后果是：那段文本的字节数照记，但 BPB 的分子算在了
    另一个 token 上 —— 数字全都在，结论悄悄错。
    """
    import pytest as _pytest

    from data.subchar import SubCharTokenizer

    tk = SubCharTokenizer(codec, chars=set("汉"))
    # 只把 IDS 表里的字纳入词表，逼出一个真·词表外字符
    tk.stoi = {k: v for k, v in tk.stoi.items() if k in ("汉", "<unk>")}
    with _pytest.raises(KeyError):
        tk.encode("A")


# ---------------------------------------------------------------------------
# 5. 产物层：存 / 载 / 补齐（管线真正调用的接口）
# ---------------------------------------------------------------------------
def test_bundle_save_load_keeps_ids_and_accounting(codec, tmp_path):
    """存→载之后，**同一个 id 序列**必须解出同样的文本、记出同样的字节。

    这条守的是分词产物的可复现性：产物会在另一次运行里被加载。
    """
    from data.subchar import SubCharBundle

    text = (PROJECT / "docs/reports/training_data.txt").read_text(encoding="utf-8",
                                                     errors="ignore")[:5000]
    b = SubCharBundle(codec, set(text))
    b.pad_to(32000)
    ids = b.encode(text)
    b2 = SubCharBundle.load(b.save(tmp_path / "tokenizer"))

    assert b2.vocab_size == b.vocab_size
    assert b2.decode(ids) == text
    assert b2.total_bytes(ids) == len(text.encode("utf-8"))


def test_vocab_survives_a_token_that_is_a_newline(codec, tmp_path):
    """词表里有「换行符」这个 token 时，存盘不能把它切成两项。

    ⚠️ 实测踩过：用 ``"\n".join`` 存词表，载入后 32,000 变 32,001，
    所有 id 错位 —— 而载入本身不报任何错。改用 JSON 才对。
    """
    import json

    from data.subchar import SubCharBundle

    b = SubCharBundle(codec, set("汉\n"))
    b.save(tmp_path / "t")
    itos = json.loads((tmp_path / "t" / "tokens.txt").read_text(encoding="utf-8"))
    assert "\n" in itos, "换行符 token 丢了"
    assert len(itos) == b.vocab_size


def test_pad_tokens_are_zero_bytes(codec):
    """补齐出来的 pad 必须 **0 字节**，且补齐**不动真实词表**。

    非零字节数会把 BPB 的分母凭空撑大 —— 分母错了，结论就没了，
    而结果文件里看不出任何异常。

    ``vocab_size`` 保持真实值、``model_vocab_size`` 才是补齐后的：
    基线表里 subchar 若报 32,000 而 char 报 23,316，看起来就像「subchar 的词表是
    char 的两倍」，而两者的**模型侧**词表其实都是 32,000（等算力协议要求如此）。
    """
    from data.subchar import SubCharBundle

    b = SubCharBundle(codec, set("汉"))
    n = b.vocab_size
    b.pad_to(n + 500)
    bts = b.byte_lengths().tolist()
    assert b.vocab_size == n, "补齐不该改真实词表"
    assert b.model_vocab_size == n + 500
    assert len(bts) == n + 500
    assert all(x == 0 for x in bts[n:]), "pad 段里有非零字节"
    assert b.name.endswith(f"pad{n + 500}")


# ---------------------------------------------------------------------------
# 6. spec 接线：`data.tokenizer: subchar` 必须真的能建出来
# ---------------------------------------------------------------------------
def test_subchar_spec_builds_and_conserves():
    """``parse_spec``/``build_from_spec`` 要认得 ``subchar``，且产物满足硬约束。

    走的是**真正会跑的代码路径**（与 sweep 配置校验同一条），不是另写一份语法。
    """
    from data.tokenizers import build_from_spec, parse_spec

    assert parse_spec("subchar")["family"] == "subchar"
    text = (PROJECT / "docs/reports/training_data.txt").read_text(encoding="utf-8",
                                                     errors="ignore")[:4000]
    b = build_from_spec("subchar", train_text=text, vocab_pad=32000)
    assert b.name == "subchar-pad32000"
    assert b.model_vocab_size == 32000
    assert b.vocab_size < 32000, "vocab_size 应是真实词表，不是补齐后的目标"
    b.assert_conservation(text)


def test_subchar_artifact_has_the_files_downstream_looks_for(tmp_path):
    """产物里必须有 ``tokenizer.json`` —— 下游用它判断「产物完整」。

    ⚠️ 子字符 bundle 不是 HF 对象，编码/解码都不经过 HF；但 pipeline 与 runner
    用 `tokenizer/tokenizer.json` 是否存在来判断分词产物是否可用。
    没有这个文件，产物会被判为「不完整」并**反复重建**（每次几十秒到几分钟）。
    """
    from data.subchar import SubCharBundle, SubCharCodec

    frames = (PROJECT / "docs/reports/training_data.txt").read_text(encoding="utf-8",
                                                        errors="ignore")[:2000]
    b = SubCharBundle(SubCharCodec.load(), set(frames))
    out = b.save(tmp_path / "tokenizer")
    assert (out / "tokenizer.json").is_file()
    assert (out / "subchar.json").is_file()
    # 能被 tokenizers 真的读起来（而不是一个空壳文件）
    from tokenizers import Tokenizer

    Tokenizer.from_file(str(out / "tokenizer.json"))
