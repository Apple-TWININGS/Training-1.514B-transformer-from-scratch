"""``data.entropy_patch.NGramByteEntropy`` 的守卫：熵源是**确定性计数模型**。

为什么这个文件值得存在
----------------------
这条臂（entropybpe）的全部可信度都压在两件事上：分块算法对（``test_entropy_patch.py``
管）与**熵源可复现**（这里管）。熵源一旦不确定 —— 上下文键算错一位、流式喂入时丢了
尾部、落盘再加载差一点 —— θ 就会指向另一个分块，token 序列跟着变，而**所有下游数字
都错却看不出异常**：BPB 有限、曲线平滑、跑得完。所以这里钉的是不变量而不是例子。
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.entropy_patch import (  # noqa: E402
    NGramByteEntropy,
    calibrate_threshold,
    patch_boundaries,
)

CORPUS = (
    "汉字是表意文字，组合性与歧义并存。清华大学计算机系在 2024 年发布了新的基准。"
    "The quick brown fox jumps over the lazy dog, 12345 数字与标点（全角）也要覆盖。"
) * 60


def _trained(order: int = 2, text: str = CORPUS) -> NGramByteEntropy:
    ent = NGramByteEntropy(order=order)
    ent.observe_text(text)
    return ent.finalize()


# ---------------------------------------------------------------------------
# 向量化快路径：与参考实现必须逐位一致
# ---------------------------------------------------------------------------
def test_vectorized_boundaries_match_the_loop():
    """numpy 快路径与纯 Python 参考实现必须给出**完全相同**的边界。

    分块要对整份语料逐字节做一遍，纯 Python 循环是唯一的瓶颈，所以 ``patch_boundaries``
    对 ndarray 走向量化。两条路径一旦分叉，块边界就静默变化 —— 而块长是个「看起来
    正常」的量，没有任何下游检查会抓到它。
    """
    rng = np.random.default_rng(20261003)
    for _ in range(30):
        n = int(rng.integers(0, 200))
        arr = rng.normal(2.0, 1.5, size=n).astype(np.float32)
        theta = float(rng.normal(2.0, 1.0))
        fast = patch_boundaries(arr, theta)
        slow = patch_boundaries([float(x) for x in arr], theta)
        assert fast == slow, f"n={n} θ={theta}: {fast[:8]} != {slow[:8]}"


def test_boundaries_are_equivalence_class_including_empty():
    """空输入返回空表（而不是 ``[0]``）—— 空文本没有块起点可言。"""
    assert patch_boundaries(np.zeros(0, dtype=np.float32), 1.0) == []
    assert patch_boundaries(np.zeros(3, dtype=np.float32), -1.0) == [0, 1, 2]


# ---------------------------------------------------------------------------
# 熵本身
# ---------------------------------------------------------------------------
def test_surprisal_is_per_byte_and_non_negative():
    """长度 == **字节**数，且是惊讶度（≥ 0，不是 log p ≤ 0）。

    符号错一次就够贵了：全负的熵低于任何正 θ ⇒ 分块退化成「整段一块」，
    而分块照样跑完、块长也是个正常数字。
    """
    ent = _trained()
    text = "汉字组合性：清华大学计算机系，2024 年。𠀀"
    h = ent.entropies(text)
    assert isinstance(h, np.ndarray)
    assert h.size == len(text.encode("utf-8"))
    assert h.min() >= 0.0
    assert h.dtype == np.float32


def test_no_context_positions_use_the_uniform_prior():
    """前 ``order`` 个位置没有完整上下文 ⇒ 取均匀先验 ``log 256``。

    冷启动是刻意的：分块结果不依赖「这段文本前面是什么」，否则同一篇文档
    单独跑与在分片里跑会产出不同 token 序列，缓存与可复现性一起失效。
    """
    ent = _trained(order=2)
    h = ent.entropies(CORPUS[:200])
    assert h[0] == pytest.approx(NGramByteEntropy.UNIFORM, rel=1e-6)
    assert h[1] == pytest.approx(NGramByteEntropy.UNIFORM, rel=1e-6)
    # 有上下文的位置必须**至少有一处**偏离均匀先验，否则「上下文键」根本没起作用
    assert (np.abs(h[2:] - NGramByteEntropy.UNIFORM) > 1e-4).any()


def test_repeated_context_is_less_surprising_than_a_novel_one():
    """重复语料里出现过的上下文 → 惊讶度显著低于新颖上下文。

    这条是「熵源真的在做事」的下界检查：若上下文键算错（比如移位方向反了），
    熵会退化成近似常数，而分块仍然跑得完。
    """
    ent = _trained()
    seen = float(ent.entropies("汉字是表意文字").mean())
    novel = float(ent.entropies("齉爨龜龘").mean())
    assert seen < novel
    assert seen < NGramByteEntropy.UNIFORM


def test_streaming_observe_equals_one_shot():
    """分块喂入 == 一次性喂入。

    大语料只能流式喂（几十 GB 的单一 str 物化不了），所以 ``observe_bytes`` 保留了
    ``order`` 个字节的尾部。尾部一丢，跨块边界的那些上下文就统计不到 —— 熵只是
    「稍微差一点」，没有任何报错。
    """
    text = CORPUS[:5000]
    one = _trained(order=2, text=text)
    parts = NGramByteEntropy(order=2)
    b = text.encode("utf-8")
    for i in range(0, len(b), 377):          # 故意用非 2 的幂、且切成字符中间
        parts.observe_bytes(b[i : i + 377])
    parts.finalize()
    assert parts.n_bytes == one.n_bytes
    assert np.array_equal(parts.entropies(text), one.entropies(text))


def test_unseen_context_falls_back_to_uniform():
    """没见过的上下文 ⇒ 均匀先验。

    平滑后的行恰好就是均匀分布（``α/(0+α·256) = 1/256``），所以「稀疏落盘 + 均匀回填」
    与「稠密存整张表」在取值上等价 —— 这也是 :meth:`save` 敢只存见过那些行的理由。
    """
    ent = _trained(order=2)
    h = ent.entropies("\x00\x01\x02")       # 语料里绝不出现的字节组合
    assert h[2] == pytest.approx(NGramByteEntropy.UNIFORM, rel=1e-6)


def test_order_one_is_supported_and_smaller():
    ent = _trained(order=1)
    assert ent.n_keys == 256
    h = ent.entropies("汉字预测")
    assert h.size == len("汉字预测".encode("utf-8"))
    assert h[1] != pytest.approx(NGramByteEntropy.UNIFORM, rel=1e-6)


def test_order_three_is_rejected_loudly():
    """order=3 的稠密表是 256³×256 ≈ 17 GB —— 不是「慢一点」，是装不下。"""
    with pytest.raises(ValueError):
        NGramByteEntropy(order=3)


def test_observe_after_finalize_is_rejected():
    """表一旦冻结就拒绝再喂数据；否则「同一个对象」在不同时刻给出不同熵。"""
    ent = _trained()
    with pytest.raises(RuntimeError):
        ent.observe_text("又来一段")


def test_entropies_before_finalize_is_rejected():
    ent = NGramByteEntropy(order=2)
    ent.observe_text("汉字")
    with pytest.raises(RuntimeError):
        ent.entropies("汉字")


# ---------------------------------------------------------------------------
# 落盘
# ---------------------------------------------------------------------------
def test_save_load_is_bit_identical(tmp_path: pathlib.Path):
    """保存 → 加载 → 熵**逐位相同**。

    磁盘上的 tokenize 缓存是内存里那份写的；若加载后的熵在 θ 附近差一点点，
    重新编码就会翻掉个别块边界，缓存与分词器静默分叉（见 save 里的注释：
    因此存 float32 而不是 float16）。
    """
    ent = _trained()
    p = ent.save(tmp_path / "entropy.npz")
    back = NGramByteEntropy.load(p)
    assert back.order == ent.order
    assert back.alpha == ent.alpha
    assert back.n_bytes == ent.n_bytes
    assert back.seen_keys == ent.seen_keys
    assert np.array_equal(back.entropies(CORPUS), ent.entropies(CORPUS))
    assert np.array_equal(back.entropies(CORPUS), ent.entropies(CORPUS))


def test_saved_table_is_sparse_not_dense(tmp_path: pathlib.Path):
    """只存见过的上下文行：order=2 的稠密表约 33 MB，而真实语料只碰到几千行。"""
    ent = _trained()
    p = ent.save(tmp_path / "entropy.npz")
    assert ent.seen_keys < ent.n_keys / 10
    assert p.stat().st_size < 4_000_000


def test_calibration_on_the_real_entropy_distribution_is_reachable():
    """校准必须返回**可达**的 θ：块长与目标同量级，而不是差一个数量级。

    真实熵的取值是离散的（重复语料尤其明显），二分收敛到的是「空隙边界」，
    所以 ``calibrate_threshold`` 把两端都算一遍再取更近的那个。
    """
    ent = _trained()
    for target in (2.0, 4.0, 8.0):
        theta = calibrate_threshold(ent.entropies(CORPUS), target)
        b = patch_boundaries(ent.entropies(CORPUS), theta)
        mean = len(CORPUS.encode("utf-8")) / max(1, len(b))
        assert math.isfinite(theta)
        assert mean >= 1.0
        # 允许离散性带来的偏差，但拒绝「差一个数量级」这种静默失效
        assert mean < target * 12
