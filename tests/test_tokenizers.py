"""``data/tokenizers.py`` 的单元测试。

重点覆盖两类**会静默毁掉全部 BPB 数字**的错误：

1. **字节表算错**。用 ``len(decode([tid]).encode("utf-8"))`` 会因 U+FFFD 而系统性虚高，
   且误差随粒度变细而增大 —— 足以反转本研究要测量的排序。守门人是「字节守恒」。
2. **WordLevel 误用**。WordLevel 把整个 pre-token 当查表单位，配合 ByteLevel/Split 时
   会把多字符 pre-token 整串变成 ``<unk>``。
"""

from __future__ import annotations

import pytest

from data.tokenizers import TokenizerBundle, build, build_from_spec

# 测试夹具语料：刻意混合 ASCII / 汉字 / 标点 / 4 字节扩展区字符 / 空白
FIXTURE = (
    "清华大学计算机系。他走进房间，看见桌上有一本书。\n"
    "机器学习与深度学习让模型学会表示。量子计算与可计算性理论。\n"
    "abc DEF 123 !@#\t制表符与换行\n换行后的𠀀四字节字符。\n"
) * 8

SPECS = ["char", "byte", "bpe-300", "bpe-800"]


@pytest.fixture(scope="module")
def bundles() -> dict[str, TokenizerBundle]:
    return {
        s: build_from_spec(s, train_text=FIXTURE, vocab_text=FIXTURE) for s in SPECS
    }


# --------------------------------------------------------------- 字节守恒
@pytest.mark.parametrize("spec", SPECS)
def test_byte_conservation_on_fixture(bundles, spec):
    """token 字节数之和必须等于原文 UTF-8 字节数 —— BPB 正确性的根本。"""
    b = bundles[spec]
    ids = b.encode(FIXTURE)
    assert b.total_bytes(ids) == len(FIXTURE.encode("utf-8"))


@pytest.mark.parametrize("spec", ["byte", "bpe-300", "bpe-800"])
def test_byte_conservation_on_arbitrary_text(bundles, spec):
    """``byte`` / ``bpe`` 是 byte-level，任何真实文本都无 OOV，因此必须始终守恒。"""
    b = bundles[spec]
    for text in [
        "新的句子，未曾出现在夹具里。",
        "第 42 章：关于 token 的一切。",
        "𠀀",  # 4 字节扩展区
    ]:
        assert b.total_bytes(b.encode(text)) == len(text.encode("utf-8"))


def test_char_conserves_on_in_vocab_heldout_text(bundles):
    """``char`` 词表有限，留出文本只能用词表内字符构造。

    （词表外字符的行为由 test_oov_is_detected_loudly 覆盖。）
    """
    b = bundles["char"]
    chars = [c for c in b._tok.get_vocab() if c not in b.meta.special_tokens]
    step = max(1, len(chars) // 60)
    text = "".join(chars[i] for i in range(0, len(chars), step))
    assert b.total_bytes(b.encode(text)) == len(text.encode("utf-8"))


@pytest.mark.parametrize("spec", SPECS)
def test_build_time_selfcheck_passes(bundles, spec):
    """构建/加载时的守恒自检不得抛错。"""
    bundles[spec].assert_conservation()


def test_wrong_bytelength_algorithm_is_actually_wrong():
    """回归测试：把「用 decode 反推字节数」钉在案上。

    若哪天有人"优化"成这种写法，本测试会证明它与守恒冲突。
    """
    b = build_from_spec("bpe-300", train_text=FIXTURE, vocab_text=FIXTURE)
    ids = b.encode(FIXTURE)
    text_bytes = len(FIXTURE.encode("utf-8"))

    correct = b.total_bytes(ids)
    wrong = sum(len(b.decode([i]).encode("utf-8")) for i in ids)

    assert correct == text_bytes
    # 错误算法在含多字节字符的文本上必然虚高（U+FFFD 是 3 字节）
    assert wrong > text_bytes, (
        "预期错误算法产生虚高的字节数；若此断言失败，说明 tokenizers 行为变了，"
        "需要重新审视 bpb.py 的注释与告警"
    )


# ----------------------------------------------------------------- 编码
@pytest.mark.parametrize("spec", SPECS)
def test_roundtrip(bundles, spec):
    b = bundles[spec]
    assert b.decode(b.encode(FIXTURE)) == FIXTURE


def test_char_is_one_token_per_character(bundles):
    b = bundles["char"]
    for text in ["清华大学计算机系", "abc", "𠀀", "混合 mixed 文本"]:
        assert len(b.encode(text)) == len(text)


def test_byte_is_one_token_per_byte(bundles):
    b = bundles["byte"]
    for text in ["清华大学计算机系", "abc", "𠀀"]:
        assert len(b.encode(text)) == len(text.encode("utf-8"))


def test_bpe_compresses_relative_to_char(bundles):
    """BPE 的 token 数应少于字符级（否则它就没有存在意义）。"""
    text = FIXTURE * 4
    assert len(bundles["bpe-800"].encode(text)) < len(bundles["char"].encode(text))


def test_larger_vocab_yields_fewer_tokens(bundles):
    text = FIXTURE * 4
    assert len(bundles["bpe-800"].encode(text)) <= len(bundles["bpe-300"].encode(text))


def test_vocab_sizes(bundles):
    assert bundles["char"].vocab_size == len(set(FIXTURE)) + 1  # +1 为 <unk>
    assert bundles["byte"].vocab_size == 257  # 256 字节 + <unk>
    assert bundles["bpe-300"].vocab_size == 300
    # 夹具语料很小，BPE 可能在达到目标词表前就用尽了可合并的 pair，
    # 因此只断言「不超过请求值」。在真实语料上会精确达到。
    assert bundles["bpe-800"].vocab_size <= 800


# ------------------------------------------------------------- 字节表细节
@pytest.mark.parametrize("spec", SPECS)
def test_special_tokens_have_zero_bytes(bundles, spec):
    b = bundles[spec]
    table = b.byte_lengths()
    vocab = b._tok.get_vocab()
    for name in b.meta.special_tokens:
        if name in vocab:
            assert int(table[vocab[name]]) == 0


@pytest.mark.parametrize("spec", SPECS)
def test_non_special_tokens_have_positive_bytes(bundles, spec):
    b = bundles[spec]
    table = b.byte_lengths()
    special_ids = {b._tok.get_vocab()[n] for n in b.meta.special_tokens if n in b._tok.get_vocab()}
    for tid in range(b.vocab_size):
        if tid in special_ids:
            continue
        assert int(table[tid]) > 0, f"{spec}: token {tid} 字节数为 0，字节表有误"


# --------------------------------------------------- 字面特殊 token 的缺口
def test_special_gap_is_zero_without_literal_special(bundles):
    """正文里没写特殊 token 的字面串时，缺口必须是 0。"""
    b = bundles["bpe-300"]
    ids = b.encode(FIXTURE)
    assert b.special_gap_bytes(ids) == 0


def test_special_gap_explains_literal_special_token(bundles):
    """正文真写了 ``<pad>`` 时，缺口恰好等于它的字面字节数 —— 且能全部解释完。

    这是 250M 探针上「少 5 字节」的真因：`<pad>` 在字节表里恒记 0 字节，
    可是它确实占着正文的 5 个字节，于是 `total_bytes` 系统性少算。
    判据是**逐字节解释完**，不是「差得不多就算了」。
    """
    b = bundles["bpe-300"]
    text = FIXTURE + "<pad><pad>" + FIXTURE
    ids = b.encode(text)
    raw = len(text.encode("utf-8"))
    gap = raw - b.total_bytes(ids)
    assert gap == 2 * len("<pad>")
    assert gap == b.special_gap_bytes(ids)


def test_byte_family_all_length_one(bundles):
    b = bundles["byte"]
    table = b.byte_lengths()
    assert int(table[1:].min()) == 1
    assert int(table[1:].max()) == 1


# ------------------------------------------------------------- OOV 检测
def test_oov_is_detected_loudly():
    """char 词表缺字时，守恒自检必须报错，而不是静默算歪 BPB。"""
    b = build("char", vocab_text="清华大学计算机系", check=False)
    with pytest.raises(AssertionError, match="字节守恒失败"):
        b.assert_conservation(probes=["包含词表外字符的句子"])


# ------------------------------------------------------------- 持久化
@pytest.mark.parametrize("spec", SPECS)
def test_save_load_is_stable(bundles, spec, tmp_path):
    b = bundles[spec]
    b.save(tmp_path / spec)
    loaded = TokenizerBundle.load(tmp_path / spec)
    assert loaded.vocab_size == b.vocab_size
    assert loaded.family == b.family
    assert loaded.encode(FIXTURE) == b.encode(FIXTURE)
    assert loaded.total_bytes(loaded.encode(FIXTURE)) == len(FIXTURE.encode("utf-8"))


# ------------------------------------------------------------- 配置解析
def test_build_from_spec_parsing():
    assert build_from_spec("char", train_text=FIXTURE).family == "char"
    assert build_from_spec("byte", train_text=FIXTURE).family == "byte"
    assert build_from_spec("bpe-300", train_text=FIXTURE).vocab_size == 300
    assert (
        build_from_spec(
            {"family": "bpe", "vocab_size": 400}, train_text=FIXTURE
        ).vocab_size
        <= 400
    )


def test_unknown_spec_rejected():
    with pytest.raises(ValueError):
        build_from_spec("wordpiece-1000", train_text=FIXTURE)
    with pytest.raises(ValueError):
        build("nope", train_text=FIXTURE)


def test_determinism():
    """同输入两次构建必须得到相同编码 —— 复现性的前提。"""
    a = build_from_spec("bpe-500", train_text=FIXTURE, vocab_text=FIXTURE)
    b = build_from_spec("bpe-500", train_text=FIXTURE, vocab_text=FIXTURE)
    assert a.encode(FIXTURE) == b.encode(FIXTURE)
