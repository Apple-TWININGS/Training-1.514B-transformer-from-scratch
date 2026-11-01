"""``data/entropy_patch.py`` 的守卫：分块必须**铺满且不重叠**。

分块的边界规则一旦含糊，**所有下游数字都会错**而看不出异常（块长决定每 token
覆盖多少字节，那是与词表大小直接对应的量）。所以这里钉的是不变量，不是例子。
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
    calibrate_threshold,
    patch_boundaries,
    spans_from_boundaries,
)


def test_boundaries_always_start_at_zero():
    """`0` 恒为块起点：漏了它第一块就没有起点，下游只会看到「块少了一个」。"""
    assert patch_boundaries([9.0, 9.0, 9.0], 1.0) == [0, 1, 2]
    assert patch_boundaries([0.0, 0.0, 0.0], 1.0) == [0]
    assert patch_boundaries([], 1.0) == []


def test_spans_tile_the_whole_text():
    """切完之后必须正好铺满 [0, n)，既不重叠也不留缝。"""
    spans = spans_from_boundaries([0, 3, 7], 10)
    assert spans == [(0, 3), (3, 7), (7, 10)]
    assert spans[0][0] == 0 and spans[-1][1] == 10


def test_entropy_must_be_per_byte_not_per_character():
    """熵序列长度必须等于**字节数**。

    按字符给熵时中文会短约 3 倍 —— 而分块照样跑得下去、块长也「看起来正常」，
    只是每块覆盖的文本少了三倍。这类静默错必须当场报出来。
    """
    text = "清华大学"                      # 4 个字符 = 12 字节
    per_char = EntropyPatcher(lambda t: [1.0] * len(t), 0.5)
    with pytest.raises(ValueError, match="逐字节"):
        per_char.patches(text)

    # 熵恒为 1.0、θ=2.0 → 没有任何字节越过阈值 → 整段就是一块
    per_byte = EntropyPatcher(lambda t: [1.0] * len(t.encode("utf-8")), 2.0)
    per_byte.assert_covers(text)
    assert per_byte.patches(text) == [(0, 12)]
    # 反过来：熵恒高于 θ ⇒ 每个字节各自成块（12 块）—— 这才是「阈值」该有的含义，
    # 第一版把这条写成了期望 1 块，测试当场报错，说明预期而不是代码错了。
    tight = EntropyPatcher(lambda t: [1.0] * len(t.encode("utf-8")), 0.5)
    assert len(tight.patches(text)) == 12


def test_assert_covers_accepts_real_text_and_empty_text():
    p = EntropyPatcher(lambda t: [float(b % 5) for b in t.encode("utf-8")], 2.0)
    for text in ("汉字组合性：清华大学计算机系，2024 年。", "ABC def 123", "，。！",
                 "mixed 混合 文本 2024"):
        p.assert_covers(text)
    p.assert_covers("")                    # 空文本不该抛错


def test_threshold_calibration_is_monotone_and_lands_near_target():
    """θ 越大块越长；校准后应落在可达区间里离目标最近的位置。"""
    ent = [float(i % 11) for i in range(2000)]      # 有限取值 → 平均块长只能离散取到
    small = calibrate_threshold(ent, 2.0)
    large = calibrate_threshold(ent, 8.0)
    assert large > small, f"θ 应随目标块长增大：{small} → {large}"

    def mean_len(theta: float) -> float:
        return len(ent) / max(1, len(patch_boundaries(ent, theta)))

    # ⚠️ 断言不能写成「目标 X ⇒ 块长 ≥ Y」：可达集合是**离散**的（熵只有有限取值），
    #    目标可能落在空隙里。校准现在的契约是「返回可达集合里最接近目标的那个」，
    #    所以只要求量级正确（差不超过一倍），而不是精确命中 ——
    #    第一版断言写的是旧行为（二分端点），改完实现它当场就红了。
    assert mean_len(small) <= 4.0, f"目标 2.0 却得到 {mean_len(small):.2f}"
    assert 4.0 <= mean_len(large) <= 12.0, (
        f"目标 8.0 却得到 {mean_len(large):.2f}（应落在可达集合里离 8 最近的位置）"
    )


# ---------------------------------------------------------------------------
# 熵来源：byte 级模型给出的**逐字节**熵
# ---------------------------------------------------------------------------
def test_byte_lm_entropy_has_one_value_per_byte():
    """熵必须逐字节 —— 长度对齐是分块能用的前提。

    ⚠️ 自回归天生只给得出 n-1 个（第 i 个字节的熵由前文预测）。第一版就少了一个，
    而 EnropyPatcher 会当场拒绝（55 ≠ 56）—— 那条不变量正是为这种事准备的。
    """
    import math

    import torch

    from data.entropy_patch import ByteLMEntropy
    from models.gpt import GPT, GPTConfig

    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=257, n_layer=1, n_head=1, n_embd=32,
                          block_size=256))
    ent = ByteLMEntropy(model, chunk=64)
    text = "汉字组合性：清华大学计算机系，2024 年。"
    h = ent(text)
    assert len(h) == len(text.encode("utf-8")), f"{len(h)} ≠ {len(text.encode())}"
    assert all(math.isfinite(x) for x in h), "熵里有非有限值"

    # 第 0 位是**均匀先验**（无上下文时的意外度）：位置 0 恒为块起点，
    # 所以这个约定对分块结果没有影响，只是为了长度对齐。
    assert abs(h[0] - math.log(257)) < 1e-9


def test_real_entropy_drives_the_patcher_end_to_end():
    """真熵接进 patcher：铺满不变量成立，且阈值确实在起作用。"""
    import torch

    from data.entropy_patch import ByteLMEntropy, EntropyPatcher
    from models.gpt import GPT, GPTConfig

    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=257, n_layer=1, n_head=1, n_embd=32,
                          block_size=256))
    ent = ByteLMEntropy(model, chunk=64)
    text = "汉字组合性：清华大学计算机系，2024 年。"

    tight = EntropyPatcher(ent, 1.0)      # θ 很低 ⇒ 切得碎
    loose = EntropyPatcher(ent, 99.0)     # θ 很高 ⇒ 整段一块
    tight.assert_covers(text)
    loose.assert_covers(text)
    assert loose.patches(text) == [(0, len(text.encode("utf-8")))]
    assert len(tight.patches(text)) > len(loose.patches(text))


# ---------------------------------------------------------------------------
# 按字符对齐：分块不许切开一个 UTF-8 字符
# ---------------------------------------------------------------------------
def test_alignment_never_splits_a_character():
    """每个块的起点都必须是**字符**起点。

    不对齐的后果很具体：论文 §5.5 已经量化了「byte 分词器在等 token 预算下连
    最后一个字符都写不完」。一个会从中间切开字符的分词器会把同一个问题掺进比较里。
    """
    from data.entropy_patch import char_aligned_patches, char_byte_starts

    text = "汉字组合性：清华大学计算机系，2024 年。ABC"
    starts = set(char_byte_starts(text))
    ent = lambda t: [float(x % 5) * 1.5 for x in t.encode("utf-8")]   # noqa: E731
    ps = char_aligned_patches(EntropyPatcher(ent, 3.0), text)
    assert all(s in starts for s, _ in ps), f"有块从字符中间开始：{ps}"

    n = len(text.encode("utf-8"))
    assert ps[0][0] == 0 and ps[-1][1] == n
    assert all(e == s2 for (_, e), (s2, _) in zip(ps, ps[1:])), "块不连续"
    assert all(e > s for s, e in ps), "有空块"


def test_alignment_does_not_collapse_the_patches():
    """对齐**不能**把边界折叠掉。

    ⚠️ 实测踩过：第一版用集合 + 去重，把 24 个边界折叠成 1 块 ——
    「整段一块」不报错、块长也是个正常值，只会在跟别的臂对比时才暴露。
    """
    from data.entropy_patch import char_aligned_patches, patch_boundaries

    text = "汉字组合性：清华大学计算机系，2024 年。ABC"
    ent = lambda t: [float(x % 5) * 1.5 for x in t.encode("utf-8")]   # noqa: E731
    raw = patch_boundaries(ent(text), 3.0)
    ps = char_aligned_patches(EntropyPatcher(ent, 3.0), text)
    assert len(raw) > 5, f"前提不成立：原始边界只有 {len(raw)} 个"
    assert len(ps) >= len(raw) / 3, (
        f"对齐把 {len(raw)} 个边界折叠成 {len(ps)} 块 —— 这正是那个 bug 的指纹"
    )


def test_calibration_returns_a_reachable_point_not_the_gap():
    """校准必须返回**可达**的最近点，而不是二分收敛到的空隙边界。

    实测：熵取值离散时（演示里是 {0,1.5,3,4.5,6}），目标块长可能落在空隙里 ——
    目标 6 字节/块、可达只有 4.9 与 59。旧实现把 θ 交在空隙边界上，实际块长 59
    （差 10 倍），而它**不报错**：只是每个 token 覆盖的字节数静默偏大，
    也就是在拿粒度完全不同的分词器比 BPB。
    """
    ent = [float(i % 5) * 1.5 for i in range(600)]

    def mean_len(theta: float) -> float:
        return len(ent) / max(1, len(patch_boundaries(ent, theta)))

    for target in (3.0, 6.0, 20.0):
        got = mean_len(calibrate_threshold(ent, target))
        assert got <= max(target * 3, 1.0), (
            f"目标 {target}，得到 {got:.2f} 字节/块 —— 落进了空隙的另一侧"
        )


def test_patch_words_reconstruct_the_original_text():
    """分块切出的「词」拼起来必须**原样**是原文。

    这是 BPB 分母的前提（每个 token 覆盖它自己的字节）。破了它不会报错，
    只会让分母偏掉 —— 所以这里把它钉成断言，而不是留给对比结果去暴露。
    """
    from data.entropy_patch import patch_words

    ent = lambda t: [float(x % 5) * 1.5 for x in t.encode("utf-8")]   # noqa: E731
    for text in ("汉字组合性：清华大学计算机系，2024 年。ABC",
                 "pure ascii text 123",
                 "，。！？",
                 ""):
        words = patch_words(EntropyPatcher(ent, 3.0), text)
        assert "".join(words) == text, f"拼不回原文：{words}"


def test_patch_words_never_split_a_character():
    """每个「词」自身必须是合法文本（不能含替换字符）。"""
    from data.entropy_patch import patch_words

    ent = lambda t: [float(x % 3) for x in t.encode("utf-8")]   # noqa: E731
    text = "汉字组合性：清华大学计算机系，2024 年。"
    for w in patch_words(EntropyPatcher(ent, 1.0), text):
        assert "\ufffd" not in w, f"片段里有替换字符 ⇒ 切开了字符：{w!r}"


# ---------------------------------------------------------------------------
# entropybpe 的机制验证：逐块编码必须与整段编码同样守恒
# ---------------------------------------------------------------------------
def test_patchwise_bpe_encoding_conserves_bytes():
    """按块编码再拼接 ⇒ 字节守恒仍成立，且合并不会跨块。

    这是「熵决定边界」在等算力协议里的可测形式：如果逐块编码与整段编码没有区别，
    这条臂就等价于普通 BPE，整条基线就白做了。
    """
    from data.entropy_patch import patch_words
    from data.tokenizers import build_from_spec

    text = ("汉字组合性：清华大学计算机系。\n" * 8) + "ABC def 123 混排文本。"
    # 用仓库现有的 BPE（小词表，训练快），只为验证机制，不代表最终配置
    bpe = build_from_spec("bpe-800", train_text=text)

    whole = bpe.encode(text)
    assert bpe.total_bytes(whole) == len(text.encode("utf-8"))

    ent = lambda t_: [float(x % 5) * 1.5 for x in t_.encode("utf-8")]   # noqa: E731
    words = patch_words(EntropyPatcher(ent, 3.0), text)
    per_patch = []
    for w in words:
        per_patch.extend(bpe.encode(w))

    assert bpe.total_bytes(per_patch) == len(text.encode("utf-8")), (
        "逐块编码后字节不守恒 —— BPB 的分母就错了"
    )
    assert bpe.decode(per_patch) == text, "逐块编码再解码应还原原文"
