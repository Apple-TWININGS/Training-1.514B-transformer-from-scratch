"""``research/scaling.py`` 的测试。

核心不是测算术（算术由 ``research.flops`` 保证），而是测**一致性**：
``scaling.py`` 与 ``research/scales.py`` 对同一档必须给出同样的参数量。
两处各有一份规模定义就是漂移与复现性事故的来源，所以这里把二者钉在一起。
"""

from __future__ import annotations

import pytest

from research.scales import SCALES, report as scale_report
from research.scaling import PRESETS, analyse, format_report


@pytest.mark.parametrize("tier", ["S", "M", "L", "XL", "1B"])
def test_presets_match_scales_py(tier):
    """PRESETS 里的 S/M/L/XL/1B 必须与 scales.py 的 SCALES 完全一致。

    两处各写一份超参就会漂移 —— 这篇论文的每个数字都挂在规模定义上。
    """
    n_layer, n_head, n_embd, block_size = PRESETS[tier]
    spec = SCALES[tier]
    assert (n_layer, n_head, n_embd, block_size) == (
        spec["n_layer"], spec["n_head"], spec["n_embd"], spec["block_size"]
    ), f"{tier} 档的配置在 PRESETS 与 SCALES 之间已经漂移"


@pytest.mark.parametrize("tier", ["S", "M", "L"])
def test_non_embedding_params_match_scales_report(tier):
    r = analyse(tier)
    ref = scale_report(tier)
    assert r.non_embedding == ref.non_embedding, (
        f"{tier}: scaling 算出 {r.non_embedding:,}，scales 算出 {ref.non_embedding:,}"
    )


def test_chinchilla_budget_is_20x_total_params():
    r = analyse("L")
    assert r.tokens == r.total * 20


def test_epochs_are_budget_over_corpus_tokens():
    r = analyse("L", tokens_budget=2_000_000_000,
                corpus_tokens={"byte": 826_310_873, "bpe-32000": 205_999_517})
    assert r.epochs["byte"] == pytest.approx(2.42, abs=0.01)
    assert r.epochs["bpe-32000"] == pytest.approx(9.71, abs=0.01)


def test_7b_costs_more_than_three_orders_of_magnitude_over_L():
    """7B 相对 L 是**数量级**的差别，不是一个"贵一点"的选项。

    这条测试的作用是把这个量级差钉住：若哪天有人调整了吞吐或 run 数，
    它仍应成立。差距约 2000 倍以上（本仓库实测约 2160 倍）。
    """
    l = analyse("L", tokens_budget=2_000_000_000)
    b7 = analyse("7b")
    ratio = b7.gpu_hours / l.gpu_hours
    assert ratio > 1000, f"7B/L 卡时比只有 {ratio:.0f}×，与预期不符"


def test_7b_does_not_fit_on_one_80gb_card():
    m = analyse("7b").mem
    assert m.params_gib > 70, "7B 光参数+优化器状态就应超过 70 GB"
    assert m.total_gib > 80, "7B 应超出单张 A800 80GB"


def test_report_renders_all_three_sections():
    rows = [analyse("L", tokens_budget=2_000_000_000,
                    corpus_tokens={"byte": 826_310_873})]
    text = format_report(rows, n_runs=18, price=8.0)
    assert "总费用" in text
    assert "墙钟" in text
    assert "语料够不够" in text
    assert "单卡显存" in text
