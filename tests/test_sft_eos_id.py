"""EOS id 必须**按分词器推导**，不能写死。

为什么要有这个文件
------------------
`sft_eos.py` 原先写死 `EOS_ID = 23316` —— 那是 **char-pad32000 的真实词表大小**
（落在补齐区里，所以永远没被任何真实 token 用过）。这套做法对 char 成立，
但换分词器就崩：

* **bpe-32000**：真实词表恰好 32000。若模型侧仍按补齐目标 32000 建，
  就**一个空位都不剩** —— EOS 会与真实 token 撞号。
  而撞号的症状不是报错，是「模型永远学不会停」⇒ 属于最难查的一类。
* 所以 `default_eos_id(bundle)` 推导「真实词表之后的第一个 id」，
  并在没有空位时**给出可操作的报错**（调大 vocab_pad）。

这个文件守住两条：
1. **向后兼容**：char-pad32000 推导出来必须仍是 23316，否则已归档的 SFT 权重全部作废；
2. **没有空位时必须报错**，而不是安静地产生一个会撞号的 id。
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import pytest  # noqa: E402

from research.sft_eos import EOS_ID, default_eos_id, wrap  # noqa: E402


class _FakeBundle:
    """替换真分词器的最小替身。

    ⚠️ 必须带上 `family/name/meta` 三个字段：`EosBundle.__init__` 会转发它们，
    少了就 AttributeError（第一版只给了两个数，test_wrap_derives_when_id_not_given
    当场抓到）。
    """

    def __init__(self, vocab_size: int, model_vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.model_vocab_size = model_vocab_size
        self.family = "fake"
        self.name = f"fake-{vocab_size}"
        self.meta = {}


def test_backward_compatible_with_char_pad32000():
    """**最关键的一条**：char-pad32000 推导出来必须还是 23316。

    否则所有已归档的 SFT 权重（含 GUI 里那几个臂）都会与新训练的 id 约定不一致 ——
    而两个 id 都能"跑起来"，只是行为不同，属于事后极难发现的偏差。
    """
    assert default_eos_id(_FakeBundle(23316, 32000)) == EOS_ID == 23316


def test_derives_for_bpe_32k_with_enough_padding():
    """bpe-32000 补齐到 33,792 ⇒ EOS = 32000（真实词表之后的第一个）。"""
    assert default_eos_id(_FakeBundle(32000, 33792)) == 32000


def test_derives_for_bpe_16k():
    assert default_eos_id(_FakeBundle(16000, 32768)) == 16000


def test_raises_when_no_free_id():
    """没有空位时必须报错，**并说清怎么办** —— 安静撞号是最坏的结局。"""
    with pytest.raises(ValueError) as e:
        default_eos_id(_FakeBundle(32000, 32000))
    msg = str(e.value)
    assert "vocab_pad" in msg, "报错必须给出可操作的下一步（调大 vocab_pad）"
    assert "32000" in msg


def test_wrap_derives_when_id_not_given():
    b = _FakeBundle(32000, 33792)
    assert wrap(b).eos_id == 32000, "wrap 不传 eos_id 时应当推导，而不是用写死的常量"
    assert wrap(b, 7).eos_id == 7, "显式传入时必须照用（给实验留口子）"


def test_real_char_bundle_still_derives_to_23316():
    """能拿到真分词器产物时，再验一遍真表（拿不到就跳过 —— 别的机器没有语料）。"""
    tok_dir = (PROJECT / "corpus" / "mnbvc-big" / "tokenized-ea33494d0e6a"
               / "char-pad32000" / "tokenizer")
    if not (tok_dir / "meta.json").is_file():
        pytest.skip("本机没有 char-pad32000 的产物（正常：语料不在每台机器上）")
    from data.tokenizers import load_bundle
    bundle = load_bundle(tok_dir)
    assert bundle.vocab_size == 23316
    assert default_eos_id(bundle) == EOS_ID
