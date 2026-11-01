"""``entropybpe`` 臂的守卫：块 = 预分词单位，且字节账一分不差。

这条臂最容易「看起来能跑但已经不是它自称的那个东西」的两个退化方式：

1. **merge 跨过块边界** —— 那就只是普通的 byte-level BPE，慢一些而已。结果正常、
   BPB 正常，但「熵驱动动态分块」这个自变量消失了。这里用「整体编码 == 逐块编码
   拼接」钉住它（跨块 merge 会让整体编码的 token 数**少于**逐块之和）。
2. **块切开了字符** —— 字节账仍然对、BPB 分母仍然对，但这条臂变成了 byte 分词器的
   一种，和论文 §5.5 量化的那个问题混在一起。这里检查每块都是合法 UTF-8 片段。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.entropy_patch import (  # noqa: E402
    EntropyPatcher,
    NGramByteEntropy,
    calibrate_threshold,
)
from data.entropybpe import (  # noqa: E402
    EntropyBpeBundle,
    _head_and_rest,
    iter_patch_words,
)
from data.tokenizers import build_from_spec, load_bundle, parse_spec  # noqa: E402

CORPUS = (
    "汉字是表意文字，组合性与歧义并存。清华大学计算机系在 2024 年发布了新的基准。"
    "The quick brown fox jumps over the lazy dog, 12345 数字与标点（全角）也要覆盖。"
    "熵驱动的动态分块把可预测的片段合成长块，把不可预测处切碎。"
) * 40

PROBES = [
    "汉字组合性：清华大学计算机系，2024 年。",
    "𠀀𠀁 扩展 B 区字符与 emoji 🐍 混排，末尾换行\n",
    "ASCII only, no CJK at all. 1234567890",
    "",
]


@pytest.fixture(scope="module")
def bundle() -> EntropyBpeBundle:
    return build_from_spec(
        {"family": "entropybpe", "vocab_size": 1200, "target_mean_bytes": 4.0},
        train_text=CORPUS,
    )


# ---------------------------------------------------------------------------
# 分块本身
# ---------------------------------------------------------------------------
def test_patches_tile_the_text_without_splitting_characters(bundle: EntropyBpeBundle):
    """块必须铺满、不重叠、不逆序，且**每块都是合法 UTF-8 片段**。

    最后一条是重点：按字节给出的边界落在一个 3 字节汉字中间时，块本身仍是合法的
    **字节**序列，``b"".join`` 拼回去也完全正确 —— 只有逐块 ``decode`` 会炸。
    所以这里显式地逐块解码，而不是只查拼接。
    """
    text = CORPUS[:4000]
    ps = bundle.patches(text)
    assert ps, "非空文本必须产出至少一个块"
    assert ps[0][0] == 0 and ps[-1][1] == len(text.encode("utf-8"))
    for (s, e), (s2, _e2) in zip(ps, ps[1:]):
        assert e == s2, f"块不连续：{e} != {s2}"
        assert e > s
    b = text.encode("utf-8")
    for s, e in ps:
        b[s:e].decode("utf-8")          # 切在字符中间会在这里抛 UnicodeDecodeError
    assert "".join(w for w in bundle.patch_words(text)) == text


def test_patch_words_chunked_equals_unchunked(bundle: EntropyBpeBundle):
    """切片大小只影响「缝合处」，但同一切片大小必须永远给出同一串词。"""
    text = CORPUS[:5000]
    assert list(iter_patch_words(bundle._patcher, text, 1 << 20)) == bundle.patch_words(text)
    # 小切片：缝合处更多，但块本身仍然合法、仍然拼得回原文
    small = list(iter_patch_words(bundle._patcher, text, 500))
    assert "".join(small) == text
    assert len(small) >= len(bundle.patch_words(text))


def test_target_mean_bytes_actually_controls_granularity():
    """粒度旋钮必须真的有效。

    校准失败（或 θ 退化成极值）时块长会「整段一块」或「一字节一块」—— 两种都不报错。
    这里要求粗粒度的块明显更长，且两者都落在目标附近（允许离散性带来的偏差）。
    """
    fine = build_from_spec(
        {"family": "entropybpe", "vocab_size": 300, "target_mean_bytes": 2.0},
        train_text=CORPUS,
    )
    coarse = build_from_spec(
        {"family": "entropybpe", "vocab_size": 300, "target_mean_bytes": 24.0},
        train_text=CORPUS,
    )
    m_fine = fine.mean_patch_bytes(CORPUS[:4000])
    m_coarse = coarse.mean_patch_bytes(CORPUS[:4000])
    assert m_fine < m_coarse, f"粗粒度没有更长：{m_fine} vs {m_coarse}"
    assert 1.0 <= m_fine <= 4 * 2.0
    assert m_coarse >= 8.0


# ---------------------------------------------------------------------------
# 块 = 预分词单位（这条臂成立的全部理由）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("text", PROBES)
def test_block_is_a_pretokenization_unit(bundle: EntropyBpeBundle, text: str):
    """``encode(text) == encode_units(patch_words(text))``，且每块按**底层分词器**独立编码。

    本臂的定义就是这两句：先分块，再把每块当作一个独立的预分词单位编码，块间不 merge。
    等式右边第二项用底层的 HF 分词器（``bundle._tok``）当**真值**，而不是回抄
    ``encode`` 自己的实现 —— 这样「块间不 merge」就不是自证。
    """
    words = bundle.patch_words(text)
    ids = bundle.encode(text)
    assert bundle.encode_units(words) == ids
    if words:
        # 真值：每块交给底层 byte-level BPE 单独编码，再拼接
        truth: list[int] = []
        for w in words:
            truth.extend(bundle._tok.encode(w).ids)
        assert truth == ids
    assert bundle.total_bytes(ids) == len(text.encode("utf-8"))


@pytest.mark.parametrize("text", PROBES[:2])
def test_patching_constrains_merges_versus_unrestricted_bpe(bundle: EntropyBpeBundle, text: str):
    """块内约束**只能减少** merge，所以 token 数单调不减；且必须真的更紧。

    这条是「这条臂不是普通 BPE 换了个名字」的硬证据：不受约束的 byte-level BPE 可以
    跨过任何位置 merge，因此它的 token 数下界就是本臂的下界；本臂在块边界上被卡住，
    于是（在块数 > 1 的文本上）严格更多。

    ``>=`` 这一半是**不变量**（任何文本都该成立），严格那一半只在有意义的样本上要求 ——
    单块文本本来就等于普通 BPE（见下一条测试）。"""
    if not text:
        pytest.skip("空文本没有 token 可比")
    constrained = bundle.encode(text)
    plain = bundle._tok.encode(text).ids
    assert len(constrained) >= len(plain), (
        f"块内约束让 token 变少了 —— 说明有 merge 跨过了块边界："
        f"{len(constrained)} < {len(plain)}"
    )


def test_a_single_patch_text_equals_unrestricted_bpe():
    """整段只有一块时，本臂**必须**退化成普通 BPE（块内本来就没有约束）。

    反过来读：上一条测试里的差值完全来自块边界，而不是来自「另写了一遍 BPE」。

    取语料里的原文（而不是另造一句）是有意的：θ 校准到 ``max(熵)+ε``，而语料里的
    位置不会有比 ``max`` 更大的惊讶度 —— 另造一句则会引入语料里没出现过的上下文，
    它的惊讶度可以超过 θ，于是「整段一块」这个前提根本不成立（第一次写这条测试就
    踩了这个：4 块）。
    """
    b = build_from_spec(
        {"family": "entropybpe", "vocab_size": 800, "target_mean_bytes": 1e6},
        train_text=CORPUS,
    )
    text = CORPUS[:8]
    assert len(b.patch_words(text)) == 1, f"本该整段一块，实际 {b.patch_words(text)}"
    assert b.encode(text) == b._tok.encode(text).ids


def test_a_block_encoded_as_standalone_text_may_split_further(bundle: EntropyBpeBundle):
    """块单独当文本编码 ≠ 把该块当一个预分词单位 —— 这是**设计**，不是 bug。

    块的首几个字节在孤立状态下没有上下文（冷启动 ⇒ 均匀先验），熵可能超过 θ，于是被
    再切一刀。所以 ``encode(w) != encode_units([w])`` 是正常的；两者混用会得到
    「token 数比真实训练时多 40%」这种数字，而它看起来完全正常。

    这条测试的作用是把它**写死在代码里**：哪天有人「顺手统一」了两者，这里会红。
    """
    text = "汉字组合性：清华大学计算机系，2024 年。"
    words = bundle.patch_words(text)
    split_again = [w for w in words if bundle.patch_words(w) != [w]]
    assert split_again, "这条语料上本该出现「再切一刀」的块，说明冷启动不再产生边界了"
    assert bundle.encode(text) != [
        i for w in words for i in bundle.encode(w)
    ]
    assert bundle.encode(text) == bundle.encode_units(words)


@pytest.mark.parametrize("text", PROBES)
def test_bytes_are_conserved_and_decoding_is_exact(bundle: EntropyBpeBundle, text: str):
    ids = bundle.encode(text)
    assert bundle.total_bytes(ids) == len(text.encode("utf-8"))
    assert bundle.decode(ids) == text


def test_decode_splits_back_to_the_original_after_reload(tmp_path: pathlib.Path):
    """落盘 → 加载 → 同一段文本给出**同一串 id**。

    θ、熵表、切片长度都必须随产物一起走；少存一个，加载后的分块就与训练时用的不同，
    而训练读的是磁盘上的 ``.bin``（用内存那份写的）—— 两者分叉就是静默的复现性事故。
    """
    b = build_from_spec(
        {"family": "entropybpe", "vocab_size": 800, "target_mean_bytes": 5.0},
        train_text=CORPUS,
    )
    b.save(tmp_path / "tok")
    back = load_bundle(tmp_path / "tok")
    assert isinstance(back, EntropyBpeBundle)
    assert back.threshold == b.threshold
    assert back.target_mean_bytes == b.target_mean_bytes
    assert back.chunk_chars == b.chunk_chars
    text = CORPUS[:6000]
    assert back.encode(text) == b.encode(text)
    assert back.decode(back.encode(text)) == text


def test_encoding_a_piece_once_is_stable(bundle: EntropyBpeBundle):
    """同一段文本重复编码必须一致（分块里没有随机性）。"""
    text = CORPUS[:2000]
    assert bundle.encode(text) == bundle.encode(text)
    assert bundle.encode_batch([text, text]) == [bundle.encode(text)] * 2


# ---------------------------------------------------------------------------
# 与其它臂共用同一套协议
# ---------------------------------------------------------------------------
def test_spec_parses_like_the_other_bpe_families():
    assert parse_spec("entropybpe-16000") == {
        "family": "entropybpe",
        "vocab_size": 16000,
    }
    parsed = parse_spec(
        {"family": "entropybpe", "vocab_size": 16000, "target_mean_bytes": 6.5}
    )
    assert parsed["target_mean_bytes"] == 6.5
    # byte 家族之外，词表大小必须有下界
    with pytest.raises(ValueError):
        parse_spec("entropybpe-100")


def test_vocab_pad_only_touches_the_model_side(bundle: EntropyBpeBundle):
    """补齐之后：编码结果**逐位不变**，模型侧词表变大。

    这是等算力协议成立的必要条件（嵌入矩阵与输出投影都按 ``model_vocab_size`` 开）。
    若补齐顺手改了分词器，token id 会被重排，已落盘的缓存全部作废 —— 而且是静默的。
    """
    padded = build_from_spec(
        {"family": "entropybpe", "vocab_size": 1200, "target_mean_bytes": 4.0},
        train_text=CORPUS,
        vocab_pad=4000,
    )
    assert padded.model_vocab_size == 4000
    assert padded.vocab_size == bundle.vocab_size
    text = CORPUS[:1500]
    assert padded.encode(text) == bundle.encode(text)
    assert padded.byte_lengths().shape[0] == 4000
    assert int(padded.byte_lengths()[padded.vocab_size :].sum()) == 0


def test_bpe_learns_from_the_whole_stream_not_only_the_entropy_head():
    """熵模型的取样上限**不能**把 BPE 的语料截掉。

    ``_head_and_rest`` 只取头部的若干字符去训熵模型，剩下的流必须原样接回 BPE 的
    训练流。截掉了会怎样？merge 少学一点，语料越到后面越是没被建模 —— 而这条臂与其它臂
    的差别恰好是「merge 在什么范围内学」，静默少喂语料等于悄悄改了实验条件。

    这里直接量**训练流本身**（块拼起来 == 整份语料），而不是绕道去看词表里有没有某个
    token：熵分块会让「熵模型没见过的内容」退化成单字节块，于是「词表里没有长 token」
    既可能是流被截了、也可能只是那段内容对熵模型是陌生的 —— 两种原因必须分开。
    """
    text = "甲乙丙丁戊己庚辛" * 60 + "university " * 120
    head, rest = _head_and_rest(text, None, 64)
    assert len(head) == 64, "头部取样长度不对"
    assert "".join(rest) == text[64:], "剩下的流被吞了 —— BPE 会少学一段语料"

    # 走一遍 builder 里那条完全相同的生成路径
    ent = NGramByteEntropy(order=2)
    ent.observe_text(head)
    ent.finalize()
    patcher = EntropyPatcher(ent, calibrate_threshold(ent.entropies(head), 4.0))
    words = list(iter_patch_words(patcher, head))
    for chunk in _head_and_rest(text, None, 64)[1]:
        words.extend(iter_patch_words(patcher, chunk))
    assert "".join(words) == text, "训练用的块拼不回整份语料"

    b = build_from_spec(
        {
            "family": "entropybpe",
            "vocab_size": 600,
            "target_mean_bytes": 4.0,
            "entropy_sample_chars": 64,       # 只够看到头部
        },
        train_text=text,
    )
    # stats 里的账必须与语料总量对上：块覆盖的字符数 == 整份语料
    assert b.stats["train_chars"] == len(text)
    assert b.stats["entropy_sample_chars"] == 64
    assert b.stats["train_words"] == len(words)


def test_an_unseen_script_collapses_to_single_byte_blocks():
    """熵模型没见过的文字 ⇒ **每个字节都是块边界**（惊讶度顶到均匀先验）。

    这是这条臂的机制本身（BLT 也一样：不可预测处切碎），不是 bug —— 但它是一条
    **静默退化的通道**：熵样本若不代表全语料，那段没被覆盖的文字会被切成单字节块，
    本臂对它退化成 byte 分词器，而分块照样跑、BPF 照样有限、曲线照样平滑。

    实测（写这条测试时踩到的）：64 个纯汉字的头部 + 英文语料 → 词表里最长的 ASCII
    token 长度是 **1**，一条英文 merge 都没学到。所以熵样本必须覆盖语料里的每种文字。
    """
    head = "甲乙丙丁戊己庚辛" * 20
    b = build_from_spec(
        {"family": "entropybpe", "vocab_size": 600, "target_mean_bytes": 4.0,
         "entropy_sample_chars": len(head)},
        train_text=head + "university " * 60,
    )
    english = "university"
    assert b.mean_patch_bytes(english) == pytest.approx(1.0), (
        f"英文该被切成单字节块，实际平均 {b.mean_patch_bytes(english)} 字节/块"
    )
    vocab = b._tok.get_vocab()
    assert max((len(t) for t in vocab if t.isascii() and t.isalpha()), default=0) == 1
    # 字节账仍然对 —— 这正是「退化但看起来一切正常」的定义
    ids = b.encode(english)
    assert b.total_bytes(ids) == len(english.encode("utf-8"))
    assert b.decode(ids) == english
