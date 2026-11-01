"""词表补齐（``pad_vocab``）与 byte 分词器的**确定性**回归测试。

这两个都是「静默出错」类的问题：编码、解码、字节守恒全都正常，只是数字在变或
条件不对等 —— 单测「跑得通」永远抓不到。因此这里盯的是**不变量**：

1. **同一分词器构建两次必须逐位相同。** 实测 ``pre_tokenizers.ByteLevel.alphabet()``
   每次调用返回的顺序都是随机的（Rust HashMap 迭代序），原先按
   ``enumerate(alphabet)`` 分配 id，导致同一配置在不同进程里得到不同的 token 编号。
   编码/解码/字节守恒全程正常，所以这个 bug 只能靠**重复构建再比对**发现。

2. **补齐只能扩大模型侧词表，不能改变编码。** 补齐的目的是让「等算力协议」真的
   成立（对齐嵌入参数量与输出投影 FLOPs），代价若是改变了 token 序列，那它就不是
   等价的对照，而是换了个分词器。
"""

from __future__ import annotations

import pytest
import torch

from data.tokenizers import (
    TokenizerBundle,
    _bytes_to_unicode,
    build_from_spec,
    pad_vocab,
)

TEXT = "清华大学计算机系。\n\n他走进房间，看见桌上有一本书。长江是中国最长的河流。"
SPECS = ["byte", "char", "bpe-4000", "bpe-16000"]


# ---------------------------------------------------------------------------
# 确定性（这里就是那个会静默复现性事故的地方）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("spec", SPECS)
def test_build_is_deterministic(spec):
    """同一配置构建多次，编码必须逐位相同。

    失败即说明分词器的 id 分配依赖了某种不确定的顺序 —— 那么
    ``run_id = sha1(config + seed)`` 的幂等性、以及已落盘的 tokenized 缓存
    与后来加载的分词器之间的一致性，就都不再成立。
    """
    first = build_from_spec(spec, train_text=TEXT).encode(TEXT)
    for _ in range(3):
        assert build_from_spec(spec, train_text=TEXT).encode(TEXT) == first, (
            f"{spec}: 重复构建产生了不同的 token 序列 —— id 分配不确定"
        )


def test_byte_ids_are_byte_values_plus_one():
    """byte 分词器的 id 语义：``id == byte + 1``（0 留给 <unk>）。

    这是 **GPT-2 bytes_to_unicode 按字节序**构造的直接结果。若哪天有人改回按
    ``ByteLevel.alphabet()`` 的顺序分配，这条会立刻失败 —— 而那正是要防的回归。
    """
    b = build_from_spec("byte", train_text=TEXT)
    raw = TEXT.encode("utf-8")
    assert b.encode(TEXT) == [x + 1 for x in raw]
    assert b.decode(b.encode(TEXT)) == TEXT
    assert b.total_bytes(b.encode(TEXT)) == len(raw)


def test_bytes_to_unicode_is_a_bijection_over_256_bytes():
    m = _bytes_to_unicode()
    assert len(m) == 256
    assert len(set(m.values())) == 256, "映射不是单射 —— 两个字节会撞到同一个字符"
    assert all(len(c) == 1 for c in m.values()), "每个字节必须恰好对应一个字符"


def test_byte_alphabet_order_is_independent_of_tokenizers_library():
    """不依赖 ``ByteLevel.alphabet()`` 的顺序，只依赖它的**集合**。

    这条说明我们选用的映射确实就是 ByteLevel 预处理使用的那一套字符
    （否则解码会坏），但顺序由我们自己定死。
    """
    from tokenizers import pre_tokenizers

    assert set(_bytes_to_unicode().values()) == set(pre_tokenizers.ByteLevel.alphabet())


# ---------------------------------------------------------------------------
# 词表补齐
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("spec", SPECS)
def test_pad_vocab_does_not_change_encoding(spec):
    """补齐后编码必须逐位不变 —— 否则它就不是等价的对照。"""
    plain = build_from_spec(spec, train_text=TEXT)
    padded = build_from_spec(spec, train_text=TEXT, vocab_pad=32000)
    assert padded.encode(TEXT) == plain.encode(TEXT)
    assert padded.decode(padded.encode(TEXT)) == TEXT


def test_pad_vocab_sets_model_vocab_size_only():
    padded = build_from_spec("byte", train_text=TEXT, vocab_pad=32000)
    # 真实词表不变（编码用）
    assert padded.vocab_size == 257
    # 模型侧词表被补齐（建模型、算参数量、算 FLOPs 用）
    assert padded.model_vocab_size == 32000
    assert padded.name == "byte-pad32000", "名字必须区分，否则磁盘缓存会互相覆盖"

    t = padded.byte_lengths()
    assert t.numel() == 32000, "字节表长度必须跟模型侧词表一致，否则索引会越界"
    assert int((t > 0).sum()) == 256, "只有真实的 256 个字节 token 有非零字节长度"
    assert int(t[1000:1100].sum()) == 0, "补齐出的槽位字节长度必须是 0"


def test_pad_vocab_keeps_encoding_but_names_the_artifact_uniformly():
    """目标小于真实词表时：**编码与模型侧词表不动**，但名字仍要带补齐目标。

    ⚠️ 这条原本断言的是「名字也不能变」，理由写在下面（怕两个内容相同的产物）——
    那个理由在 2026-10-04 被实测推翻了，改的是断言、不是行为：

    ``stage_tokenize`` 的产物**目录名**来自**探针**——它在 ``train_text="占位"`` 上
    现建一个分词器（词表只有几百），所以 ``target > 探针词表`` 恒成立，名字必然带
    后缀。而真语料上训出来的 bundle 若自然词表 ≥ 目标（``bpe-32000`` + pad 32000
    就是），旧代码提前返回、名字**不带**后缀。于是目录叫 ``bpe-32000-pad32000``、
    产物内部 ``meta.name`` 叫 ``bpe-32000`` —— 任何按 meta.name 找目录的代码都
    静默失败（``eval_windows`` 把六个变体全判成「checkpoint 缺失」，rc 仍是 0）。

    另外那个「两个产物」的担心方向是反的：**旧的**行为才会让 ``--vocab-pad 100``
    与不补词表**撞同一个目录名**（探针都叫 ``byte``），于是后者复用前者的缓存。
    """
    b = build_from_spec("byte", train_text=TEXT)          # 词表 257
    same = build_from_spec("byte", train_text=TEXT, vocab_pad=100)
    # 真实词表与模型侧词表都不动（100 < 257，补不了也不该补）
    assert same.model_vocab_size == b.model_vocab_size == 257
    assert same.vocab_size == b.vocab_size == 257
    # 编码逐位不变
    assert same.encode(TEXT) == b.encode(TEXT)
    # 名字带上目标 —— 与探针口径一致，也和「没补词表」那次区分开
    assert same.name == "byte-pad100"


def test_pad_vocab_name_matches_the_probe_when_the_vocab_is_learned():
    """**词表是学出来的**时候，产物名必须与探针算出的目录名一致。

    这是那个真 bug 的最小复现：``bpe-*`` 的探针词表（几百）与真 bundle 的词表
    （几千～几万）不同，一旦真词表 ≥ 补齐目标，两边就会给出不同的名字。
    """
    # 真 bundle：小语料 + 小词表，让自然词表**超过**补齐目标
    real = build_from_spec("bpe-1000", train_text=TEXT, vocab_pad=300)
    probe = build_from_spec("bpe-1000", train_text="占位", vocab_pad=300)
    assert real.vocab_size > 300, "本用例要求自然词表超过补齐目标"
    assert real.name == probe.name, (
        f"产物名与探针名不一致：{real.name!r} vs {probe.name!r} —— "
        f"磁盘目录是按探针命名的，不一致就会让下游找不到产物"
    )
    # 模型侧词表仍然不小于真实词表（否则就是把模型建小了）
    assert real.model_vocab_size >= real.vocab_size


def test_pad_vocab_survives_save_load(tmp_path):
    padded = build_from_spec("char", train_text=TEXT, vocab_pad=32000)
    padded.save(tmp_path)
    back = TokenizerBundle.load(tmp_path)

    assert back.model_vocab_size == 32000
    assert back.vocab_size == padded.vocab_size
    assert back.name == padded.name
    assert back.byte_lengths().numel() == 32000
    assert back.encode(TEXT) == padded.encode(TEXT)
    back.assert_conservation()          # 守恒自检必须仍通过


def test_pad_vocab_aligns_parameters_and_flops():
    """补齐的**目的**：让六个分词器的总参数与每 token 算力完全相同。

    不补时 L 档总参数跨 28%（86.0M → 110.4M）、每 token 算力跨 23.4%
    （624.8M → 771.0M），即「等算力协议」名不副实，且偏差方向固定地偏袒
    大词表（细粒度）分词器。
    """
    from research.scales import report as scale_report

    r = scale_report("L")
    targets = {build_from_spec(s, train_text=TEXT).vocab_size for s in SPECS}
    totals = {r.total(32000) for _ in targets}          # 补齐后统一用 32000
    flops = {6 * r.non_embedding + 12 * r.n_layer * r.block_size * r.n_embd
             + 6 * 32000 * r.n_embd for _ in targets}

    assert len(totals) == 1, "补齐后总参数必须只有一个值"
    assert len(flops) == 1, "补齐后每 token 算力必须只有一个值"

    # 对照：不补齐时确实不一致（这条防止有人把补齐拿掉却以为没影响）
    unpadded_totals = {r.total(v) for v in (257, 4000, 16000, 23316, 32000)}
    assert len(unpadded_totals) > 1, "不补齐时总参数量本来就应当不同"


def test_pad_vocab_returns_same_object():
    b = build_from_spec("byte", train_text=TEXT)
    assert pad_vocab(b, 32000) is b
