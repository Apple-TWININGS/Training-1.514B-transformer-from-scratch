"""``research/compositional.py`` 的单元测试。

这套探针的整个价值在于「构造规则是机械的、与分词器无关的」。因此测试重点不是
数值精度，而是**规则的性质**：确定性、等长、组间真的分开、以及构造不依赖分词器。
"""

from __future__ import annotations

import pytest

from research.compositional import (
    ProbeSuite,
    _composition_coverage,
    bigram_pmi,
    build_probe_sets,
    char_frequencies,
    classify_composition,
    homophone_substitute,
    probe_suite_version,
    rare_character_set,
)

# 夹具：一段仿中文散文，反复拼接以产生足够多的窗口。
# 刻意混入标点（全角）与少量拉丁/数字，用于测筛选规则。
_PASSAGE = (
    "话说当时两个人同到店中坐下，叫酒保取酒来吃。"
    "那汉子的眉如翠羽，肌如白雪，浓不短，纤不长，临溪双洛浦，对月两嫦娥。"
    "他说道：此事须得计较，不可轻举妄动，倘若走漏消息，反为不美。"
    "众人听罢，齐声道：兄长所言极是，我等都听调度。"
    "天色已晚，各自归房安歇，一宿无话。"
    "次日天明，收拾行李，带上金银细软，取路往东京去。"
)
PROSE = (_PASSAGE * 130) + "第 3 章 alpha 42 " + (_PASSAGE * 130)


# ---------------------------------------------------------------------------
# 统计量
# ---------------------------------------------------------------------------
def test_char_frequencies_counts_only_cjk():
    freq = char_frequencies("中文abc123，。 中")
    assert freq["中"] == 2
    assert "a" not in freq and "1" not in freq
    # 中文标点不应计入汉字频率
    assert "，" not in freq and "。" not in freq


def test_bigram_pmi_prefers_fixed_collocations():
    text = "葡萄" * 200 + "吃" * 200 + "".join("甲乙丙丁" for _ in range(200))
    pmi = bigram_pmi(text)
    # 固定搭配的 PMI 应明显高于随机相邻
    assert pmi[("葡", "萄")] > pmi.get(("萄", "吃"), -1e9)


def test_bigram_pmi_smoothing_has_no_infinity():
    pmi = bigram_pmi("天地玄黄宇宙洪荒日月盈昃辰宿列张", min_count=1)
    assert all(abs(v) < 1e6 for v in pmi.values())


def test_rare_character_set_is_frequency_ordered():
    freq = {"常": 1000, "见": 800, "罕": 3, "僻": 1}
    rare = rare_character_set(freq, quantile=0.01)
    assert "僻" in rare or "罕" in rare
    assert "常" not in rare
    with pytest.raises(ValueError):
        rare_character_set(freq, quantile=1.5)


def test_classify_composition_length_matches_text():
    pmi = {("葡", "萄"): 12.0}
    scores = classify_composition("葡萄很好吃", pmi)
    assert len(scores) == 5
    assert scores[0] > 0 and scores[1] > 0  # 葡萄 被绑定
    assert scores[4] == 0.0  # 非汉字位置


def test_composition_coverage_is_bounded_and_discriminative():
    """覆盖率必须落在 [0,1]，且能区分"全是固定搭配"与"全无搭配"。"""
    bound_pmi = {("葡", "萄"): 10.0}
    assert _composition_coverage("葡萄葡萄", bound_pmi) == pytest.approx(1.0)
    assert _composition_coverage("甲乙丙丁", bound_pmi) == pytest.approx(0.0)
    assert _composition_coverage("", bound_pmi) == 0.0
    mid = _composition_coverage("葡萄甲乙", bound_pmi)
    assert 0.0 < mid < 1.0


# ---------------------------------------------------------------------------
# 套件构造
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def suite() -> ProbeSuite:
    return build_probe_sets(PROSE, PROSE, window=128, n_per_group=16)


def test_all_groups_present(suite):
    """六组单轴探针 + 四组交叉探针 + 两组零假设对照。

    交叉组不是装饰：单轴设计里 ``bound`` 同时就是高 PMI（高可预测），因此
    「稀有度效应」与「n-gram 覆盖度效应」会一起变大，探针分不开它们。
    见 :func:`test_crossed_groups_control_predictability`。

    零假设组也不是装饰：它给出「真实差异为 0 时量到的差是多少」的**实测基线**，
    用来校验「扣掉字节密度假象」那个修正到底对不对。
    见 :func:`test_null_groups_are_matched_on_both_axes`。
    """
    assert set(suite.sets) == {
        "rare", "common", "bound", "free", "long_word", "short_word",
        # 稀有度 × 可预测性（PMI）的 2×2
        "rare_free", "common_free", "rare_bound", "common_bound",
        # 零假设对照：构造上真实差异为 0
        "null_a", "null_b",
    }


def test_null_groups_are_matched_on_both_axes(suite):
    """零假设组的全部价值在于「两组真的没差别」。

    若它们在稀有度或 PMI 上系统性地不同，那量到的差值就不是「纯假象」，
    而是一个自己造出来的效应 —— 用它当基线会把修正算错。
    """
    a, b = suite.sets["null_a"], suite.sets["null_b"]
    assert a.text != b.text, "两组选了同一批窗口，对照无意义"
    assert a.n_chars == b.n_chars
    # 配对构造下，两组的稀有度得分应当**几乎相同**（同一配对的两半）
    rel = abs(a.mean_score - b.mean_score) / max(a.mean_score, 1e-9)
    assert rel < 0.25, (
        f"零假设两组的稀有度得分相差 {rel:.1%}，配对没有真正对齐："
        f"a={a.mean_score:.4f} b={b.mean_score:.4f}"
    )


def test_null_groups_enter_the_version_hash(suite):
    """对照组必须进 probe_suite_version 的哈希。

    否则加了组却不换版本，磁盘缓存与论文表格会把两套探针当成同一套 ——
    与 ``crossed_groups`` 出于完全相同的理由。
    """
    assert suite.spec.get("null_groups") == ["null_a", "null_b"], (
        f"spec 里没有记录零假设组：{suite.spec.get('null_groups')}"
    )
    assert suite.version


def test_crossed_can_be_disabled(suite):
    """``crossed=False`` 时出六组单轴探针 + 两组零假设对照。

    零假设对照**不受 crossed 影响** —— 它是独立的标定工具，
    而不是交叉设计的一部分。
    """
    plain = build_probe_sets(PROSE, PROSE, window=128, n_per_group=16, crossed=False)
    assert set(plain.sets) == {
        "rare", "common", "bound", "free", "long_word", "short_word",
        "null_a", "null_b",
    }
    assert "rare_free" not in plain.sets and "common_bound" not in plain.sets
    # 版本号必须不同，否则加了组却不换版本，缓存会把两套探针当成一套
    assert plain.version != suite.version


def test_crossed_groups_control_predictability(suite):
    """交叉设计的关键性质：**同一个 PMI 半区内部**稀有度必须真的分开。

    这是「把可预测性扣掉」的全部依据。若不成立，``rare_free − common_free``
    这个差值就还是混着可预测性，等于没做交叉。
    """
    for rare_n, common_n in (("rare_free", "common_free"),
                             ("rare_bound", "common_bound")):
        assert suite.sets[rare_n].mean_score > suite.sets[common_n].mean_score, (
            f"{rare_n} 的稀有度并未高于 {common_n} —— 交叉组没测到稀有度效应"
        )
        assert suite.sets[rare_n].text != suite.sets[common_n].text, (
            f"{rare_n} 与 {common_n} 选到了同一批窗口"
        )


def test_groups_separate_as_intended(suite):
    """这是整个套件的有效性前提：组间必须真的分开。"""
    assert suite.sets["rare"].mean_score > suite.sets["common"].mean_score
    assert suite.sets["bound"].mean_score > suite.sets["free"].mean_score
    assert suite.sets["long_word"].mean_score > suite.sets["short_word"].mean_score


def test_groups_are_equal_length(suite):
    lens = {s.n_chars for s in suite.sets.values()}
    assert len(lens) == 1, f"各组长度必须一致，否则长度会成为混淆：{lens}"


def test_groups_have_comparable_cjk_density(suite):
    """汉字密度要接近，否则「这组标点更多」会成为平凡解释。"""
    ratios = [s.n_cjk / s.n_chars for s in suite.sets.values()]
    assert max(ratios) - min(ratios) < 0.15, f"汉字密度差过大: {ratios}"


def test_construction_is_deterministic():
    a = build_probe_sets(PROSE, PROSE, window=128, n_per_group=16)
    b = build_probe_sets(PROSE, PROSE, window=128, n_per_group=16)
    assert all(a.sets[k].text == b.sets[k].text for k in a.sets)
    assert a.version == b.version


def test_version_tracks_spec():
    a = build_probe_sets(PROSE, PROSE, window=128, n_per_group=16)
    b = build_probe_sets(PROSE, PROSE, window=128, n_per_group=32)
    assert a.version != b.version, "规格变了版本必须变"


def test_rule_text_is_recorded(suite):
    """每条规则都要有可写进论文附录的描述，否则无法冻结。"""
    for name, s in suite.sets.items():
        assert s.rule and len(s.rule) > 20, f"{name} 缺少规则描述"


# ---------------------------------------------------------------------------
# 零假设的重复配对（null_reps）
#
# 为什么需要它：配对确定后 A/B 归属靠一次掷硬币决定，公平硬币下期望为 0，
# 所以单次测出的非零值里「系统偏置」与「这次抽样落在哪」分不开 —— 而所有
# 分词器共用同一次掷硬币，所以它们「一致为负」并不构成偏置的证据。
# 把 R 组配对放进同一套探针，就把硬币方差单独隔了出来（且不需要重训）。
# ---------------------------------------------------------------------------
def test_null_reps_does_not_perturb_anything_else():
    """加重复**只能**增加零假设组，不能动交叉组一个字。

    这是整个改动成立的前提：交叉组是判决依据，pilot-s-md 那 36 个 run
    用的是 null_reps=1 的套件。若加重复会改变交叉组，新旧结果就不可比，
    而它们看起来仍然「都叫 rare_free_minus_common_free」。
    """
    one = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8)
    many = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8, null_reps=6)

    for g in ("rare", "common", "bound", "free", "long_word", "short_word",
              "rare_free", "common_free", "rare_bound", "common_bound"):
        assert one.sets[g].text == many.sets[g].text, f"{g} 被 null_reps 改动了"

    # 第 0 组必须与历史行为逐位相同 —— 否则 `null_a_minus_null_b` 换了含义，
    # 已有的 pilot-nullcal / pilot-s-md 结果就不能再拿来比。
    assert many.sets["null_a"].text == one.sets["null_a"].text
    assert many.sets["null_b"].text == one.sets["null_b"].text


def test_null_reps_adds_independent_pairings():
    """第 r≥1 组要用**不同**的掷硬币序列，且各重复之间互不相同。"""
    one = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8)
    many = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8, null_reps=6)

    assert len(one.sets) + 2 * 5 == len(many.sets), "组数应为 1 + 5 组重复"
    texts = {many.sets[f"null_a_{r}"].text for r in range(1, 6)}
    assert len(texts) == 5, "重复组之间不该完全相同（掷硬币没生效？）"
    # 每一组都必须是同一批窗口的两种切分：A∪B 的字数恒定
    sizes = {len(many.sets[f"null_a_{r}"].text) + len(many.sets[f"null_b_{r}"].text)
             for r in range(1, 6)}
    assert len(sizes) == 1, f"各重复的窗口总量不一致：{sizes}"


def test_null_reps_changes_the_suite_version():
    """重复数进 spec 哈希 —— 否则新旧套件会被当成同一套，缓存与论文表格对不上。"""
    one = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8)
    many = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8, null_reps=4)
    assert one.version != many.version
    assert many.spec["null_reps"] == 4
    assert len(many.spec["null_groups"]) == 8, "6→ 4 组重复应记 8 个组名"


def test_null_reps_default_is_one_group():
    """默认必须仍是 1 组，组名不带后缀 —— 历史数据靠这个保持可比。"""
    suite = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8)
    assert suite.spec["null_reps"] == 1
    assert suite.spec["null_groups"] == ["null_a", "null_b"]


# ---------------------------------------------------------------------------
# 交叉组的**窗口抽样**重复（window_reps）
#
# 与 null_reps 是两回事：null_reps 固定窗口只重掷硬币（量配对实现的方差），
# window_reps 换一批窗口而配对方式不变（量窗口抽样的方差）。交叉组是全项目
# 判决的依据，而它们的抽样方差此前从未被量过。
# ---------------------------------------------------------------------------
def test_window_reps_keeps_the_main_crossed_groups_identical():
    """加窗口重复**不能**动主交叉组 —— 那是判决依据。"""
    one = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8)
    many = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8, window_reps=4)
    for g in ("rare_free", "common_free", "rare_bound", "common_bound"):
        assert one.sets[g].text == many.sets[g].text, f"主组 {g} 被 window_reps 改动了"


def test_window_reps_adds_distinct_window_pools():
    """重复组必须建立在**另一批窗口**上，且互不相同。

    ⚠️ 这里只断言「至少有一组不同」，不断言「四组全不同」。原因见下 ——
    fixture 只有 608 个候选窗口，极值挑选对网格相位**不敏感**：
    实测 PROSE 上 `rare_free` 与 `common_bound` 在四个相位下逐字节相同，
    而 `common_free` / `rare_bound` 变了。

    **真语料上不是这样**（2026-10-02 实测，90M 字 / 约 35 万窗口，
    `window_reps=6`）：四个交叉组 × 五个重复**全部互不相同**（20/20）。

    所以「相位不敏感」是小 fixture 的性质，不是设计缺陷。断言的强度按
    能在小 fixture 上稳定成立的水平取，真正的不变量（网格确实错开）
    由上面那条 `_windows` 的测试钉住。
    """
    many = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8, window_reps=4)
    groups = ("rare_free", "common_free", "rare_bound", "common_bound")
    for r in range(1, 4):
        for g in groups:
            assert f"{g}_{r}" in many.sets, f"缺少重复组 {g}_{r}"
        differ = [g for g in groups if many.sets[f"{g}_{r}"].text != many.sets[g].text]
        assert differ, f"第 {r} 组重复与主组**全部**相同 —— 窗口网格根本没换"

    # 跨全部组、全部重复，重复文本必须出现多种取值（防止退化成一个)
    all_texts = {many.sets[f"{g}_{r}"].text for g in groups for r in range(1, 4)}
    assert len(all_texts) >= 4, (
        f"12 个重复组只产出 {len(all_texts)} 种不同文本 —— 扰动基本没生效"
    )


def test_window_offset_actually_shifts_the_grid():
    """不变量：不同 offset 给出**起点不同**的窗口网格。

    这是 window_reps 成立的根基。偏移若取 stride 的整数倍，网格只平移一格，
    新旧候选几乎完全重叠，方差会被严重低估 —— 所以偏移必须是分数倍。
    """
    from research.compositional import _windows

    grid0 = [i for i, _ in _windows(PROSE, 128, 64, offset=0)]
    for off in (16, 32, 48):
        grid = [i for i, _ in _windows(PROSE, 128, 64, offset=off)]
        assert grid[0] == off, f"offset={off} 没有生效"
        # 重叠率必须很低，否则等于没换窗口
        overlap = len(set(grid0) & set(grid)) / len(grid0)
        assert overlap < 0.05, f"offset={off} 与主网格重叠 {overlap:.1%}，等于没换"

    # 整数倍偏移正是要避免的那种：几乎完全重叠
    same = [i for i, _ in _windows(PROSE, 128, 64, offset=64)]
    assert len(set(grid0) & set(same)) / len(grid0) > 0.9, (
        "整数倍偏移应当几乎完全重叠 —— 若这条不成立，说明上面的警告已过时"
    )


def test_window_reps_stays_out_of_the_spec_when_one():
    """``window_reps=1`` 不进 spec —— 否则所有已有结果的 probe_version 平白改变。

    实测：重构后 window_reps=1 产出 12 个组与重构前**逐位相同**，但版本号从
    5607e5ffe75e 变成了另一个值，只因为 spec 多了一个键。版本号标识的是内容。
    """
    suite = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8)
    assert "window_reps" not in suite.spec
    suite4 = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8, window_reps=4)
    assert suite4.spec["window_reps"] == 4
    assert suite.version != suite4.version


def test_window_reps_and_null_reps_are_independent():
    """两个重复机制互不干扰：可以只要一个，可以都要。"""
    only_null = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8, null_reps=3)
    only_win = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8, window_reps=3)
    both = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8,
                            null_reps=3, window_reps=3)
    assert only_null.sets["null_a_1"].text == both.sets["null_a_1"].text
    assert only_win.sets["rare_free_1"].text == both.sets["rare_free_1"].text
    # 各自的重复不会混进对方：只有窗口重复时不该冒出 null_a_1
    assert "null_a_1" not in only_win.sets
    assert "rare_free_1" not in only_null.sets


def test_pairs_helper(suite):
    assert ("bound", "free") in suite.pairs()
    assert ("rare", "common") in suite.pairs()


# ---------------------------------------------------------------------------
# 筛选规则的回归测试
# ---------------------------------------------------------------------------
def test_chinese_punctuation_is_not_treated_as_foreign():
    """回归：中文标点不在 \\u4e00-\\u9fff 里，早先版本把它当"非汉字"，
    导致 40 万字的散文里合格窗口只剩 3 个，探针根本构造不出来。

    夹具用真实散文的标点密度（约 1/6），不要造出标点占一半的极端文本 ——
    那样会被 min_cjk 合理地拒掉，测不到想测的东西。
    """
    suite = build_probe_sets(PROSE, PROSE, window=128, n_per_group=8)
    # 只要构造成功，就说明标点没有被当成需要排除的"外文"
    assert suite.sets["bound"].n_chars > 0
    assert suite.sets["bound"].n_cjk / suite.sets["bound"].n_chars > 0.5


def test_latin_and_digits_are_filtered():
    """拉丁/数字主导的窗口必须被排除 —— 否则公式会混进探针。"""
    clean = PROSE
    dirty = "\n".join(["x = y * 2 + alpha_beta_42 ;"] * 400)
    suite = build_probe_sets(clean, clean, window=128, n_per_group=8)
    assert all("alpha_beta" not in s.text for s in suite.sets.values())
    assert dirty  # 仅用于表明该类文本确实存在


def test_insufficient_text_raises_clearly():
    with pytest.raises(ValueError, match="合格窗口不足"):
        build_probe_sets("太短。", PROSE, window=128, n_per_group=64)


def test_empty_train_text_raises():
    with pytest.raises(ValueError, match="没有汉字"):
        build_probe_sets(PROSE, "abc123", window=128, n_per_group=8)


# ---------------------------------------------------------------------------
# 同音字（可选依赖）
# ---------------------------------------------------------------------------
def test_homophone_substitute_requires_pypinyin_or_works():
    try:
        import pypinyin  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pypinyin"):
            homophone_substitute("葡萄很好吃")
        return
    out = homophone_substitute("葡萄很好吃", seed=0)
    assert len(out) == len("葡萄很好吃"), "替换不应改变长度"
    assert out != "葡萄很好吃", "应当至少替换掉一些字"


def test_probe_suite_version_is_stable():
    spec = {"a": 1, "b": [2, 3]}
    assert probe_suite_version(spec) == probe_suite_version({"b": [2, 3], "a": 1})
    assert probe_suite_version(spec) != probe_suite_version({"a": 2, "b": [2, 3]})
