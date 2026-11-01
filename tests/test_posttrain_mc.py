"""对照表与显著性的守卫。

两个理由：

1. **并列必须显示成并列。** 四档的 ``cloze_exact`` 全是 0.00 —— 若按「排序后取位置」
   给名次，会印出 base=1 / cpt=2 / sft=3 / dpo=4 这样一张**看起来像有排序**的表，
   而实际上四者完全无法区分。那正是修复前面板「白跑四次」的翻版：把噪声当结论。
2. **方向不能写反。** ``val_bpb`` 与 ``repeated`` 是越低越好，写反了冠军会变成最差的那档。

⚠️ 显著性也要钉住：同一批题喂给四档模型是**配对**数据，用两独立比例检验会高估方差。
这里用极端构造验证 McNemar 确实按配对算（完全一致 ⇒ p=1.0；反过来才发现）。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research import posttrain_mc as MC  # noqa: E402


def _panels(**over):
    """四档的合成面板：默认全部相同，便于构造「并列」与「方向」两类用例。"""
    base = {"format_raw": 0.0, "format_instruct": 0.0, "cloze_exact_raw": 0.0,
            "cloze_exact_instruct": 0.0, "cloze_prefix4_raw": 0.0,
            "cloze_prefix4_instruct": 0.0, "repeated_raw": 0.5,
            "repeated_instruct": 0.5, "val_bpb": 2.0,
            "mc_acc": 0.5, "mc_rank": 2.0, "mc_mrr": 0.5}
    out = {s: dict(base) for s in MC.STAGES}
    for stage, vals in over.items():
        out[stage].update(vals)
    return out


def test_identical_values_rank_as_tied_not_1_2_3_4():
    """全 0 的指标必须四档并列第 1，而不是被排成 1/2/3/4。"""
    panels = _panels()
    _, rank = MC.ranked(panels, "cloze_exact_raw")
    assert set(rank.values()) == {1}, f"并列被排成了名次：{rank}"
    assert MC.champions(panels, "cloze_exact_raw") == list(MC.STAGES)


def test_ordering_respects_direction_for_lower_is_better():
    """val_bpb 越低越好：0.5 那档必须排第一，且名次不与值的大小同向。"""
    panels = _panels(dpo={"val_bpb": 0.5}, cpt={"val_bpb": 3.0})
    order, rank = MC.ranked(panels, "val_bpb")
    assert order[0] == "dpo" and rank["dpo"] == 1
    assert rank["cpt"] == 4, "val_bpb 写成了越高越好"


def test_higher_is_better_direction_for_mc_acc():
    panels = _panels(dpo={"mc_acc": 0.92}, cpt={"mc_acc": 0.2})
    order, rank = MC.ranked(panels, "mc_acc")
    assert order[0] == "dpo" and rank["cpt"] == 4


def test_degenerate_metric_is_excluded_from_contradiction_verdict():
    """四档并列的指标既不能说 A 好也不能说 B 好，不参与「矛盾」判定。"""
    panels = _panels(dpo={"mc_acc": 0.9})
    c = MC.contradictions(panels)
    assert "cloze_exact_raw" in c["degenerate_metrics"]
    assert c["per_metric_winner"]["mc_acc"] == ["dpo"]


def test_legacy_drift_flags_incomparable_runs():
    old, new = _panels(), _panels(cpt={"val_bpb": 2.5})
    d = MC.legacy_drift(old, new)
    assert not d["comparable"] and d["at"] == "cpt.val_bpb"
    assert MC.legacy_drift(_panels(), _panels())["comparable"]


def test_wilson_ci_brackets_the_point_estimate_and_stays_in_range():
    lo, hi = MC.wilson_ci(79, 100)
    assert lo < 0.79 < hi
    assert 0.0 <= MC.wilson_ci(0, 10)[0] and MC.wilson_ci(10, 10)[1] <= 1.0


def test_mcnemar_is_paired_not_two_independent_proportions():
    same = [1, 0, 1, 0, 1, 0]
    assert MC.mcnemar_p(same, same) == 1.0, "完全一致应当毫无证据"
    # 20 对反向翻转：两个边际比例完全相同（各 0.5），只有配对才看得出「换了 20 道题」
    a = [1] * 20 + [0] * 20
    b = [0] * 20 + [1] * 20
    assert MC.mcnemar_p(a, b) > 0.05
    # 单向碾压才显著
    c = [1] * 20 + [0] * 20
    d = [0] * 20 + [0] * 20
    assert MC.mcnemar_p(c, d) < 0.01


def test_clean_recheck_drops_only_the_leaked_items():
    """剔除泄漏条目后重算：分母变小，且被剔除的那几条不再计入。"""
    import json
    import tempfile

    from research.posttrain_mc_contamination import clean_recheck

    n = 100
    hits = [1] * 76 + [0] * 24          # 76 条对
    fake = {"items": "synthetic", "n_items": n,
            "stages": {s: {"n": n, "acc": 0.76, "ranks": [1] * n, "hits": hits}
                       for s in MC.STAGES}}
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "probe.json"
        p.write_text(json.dumps(fake), encoding="utf-8")
        # 剔除 4 条**答对的** ⇒ 干净集 96 条里对 72 条 = 0.75，必须低于 0.76
        r = clean_recheck({0, 1, 2, 3}, n, str(p))
    assert r["n_leaked"] == 4 and r["n_keep"] == 96
    assert r["stages"]["base"]["acc_clean"] == pytest.approx(72 / 96)
    assert r["stages"]["base"]["acc_clean"] < r["stages"]["base"]["acc_all"]
