"""``research/loss_guard.py`` 的测试：**判据只能定级，阈值必须被实测数夹住**。

这一批测试的由来是一个差点发生的误杀：``wait_then_cpt.py`` 用 ``LOSS_MAX = 4.5``
卡前 50 步窗口均值，而 ``lr=3e-4`` 的正常轨迹首个窗口是 **5.3386**（先冲高再回落）。
所以这里的每一条都在钉同一件事：**判据不许在任何单个窗口上开杀**。

真实数列一律从 ``research/results/lr-probe.json`` 读，不手抄
（产物不在盘上就 skip —— 那是别的代理的在飞产物，不该让本文件变红）。
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from research import loss_guard as LG  # noqa: E402

LR_PROBE = PROJECT / "research" / "results" / "lr-probe.json"


def _probe() -> dict:
    if not LR_PROBE.is_file():
        pytest.skip(f"{LR_PROBE.name} 不在盘上（在飞产物）—— 真实数列读不到")
    return json.loads(LR_PROBE.read_text(encoding="utf-8"))


def _arm(lr: float) -> dict:
    for a in _probe()["arms"]:
        if abs(a["lr"] - lr) < 1e-12:
            return a
    raise AssertionError(f"lr-probe.json 里没有 lr={lr} 这一臂")


def _baseline() -> float:
    return _probe()["baseline"]["mean_over_batches"]


def test_the_old_absolute_threshold_would_have_killed_a_healthy_run():
    """**这就是那条被作废的判据的现场**：旧的绝对阈值会杀掉一个健康 run。

    旧规则是 ``loss <= 4.5``（``wait_then_cpt.py:52`` 的 ``LOSS_MAX``），卡的是前 50 步
    窗口均值 —— 与 ``arms[*].window50[0]`` **同一个统计量**。``5.3386 > 4.5``，
    所以旧规则在第 50 步就会 SIGTERM。留着这条测试，是为了让「为什么不能有绝对阈值」
    永远有一个可执行的反例，而不是一句散文。
    """
    win = _arm(3e-4)["window50"]
    assert win[0] > 4.5, "反例失效了：这一臂的首窗已经不在 4.5 之上了"
    assert LG.should_kill(win, baseline_mean=_baseline()) is False, (
        "先冲高再回落被误判成故障 —— 这正是要防的误杀"
    )


def test_real_rise_then_fall_is_classified_as_transient_not_fault():
    """真实 ``lr=3e-4`` 轨迹：冲上基线之上、再落回基线之下 ⇒ 暂态，**不许杀**。"""
    win = _arm(3e-4)["window50"]
    base = _baseline()
    assert max(win) > base and min(win) < base, "这一臂已经不是「冲高再回落」的形状了"
    assert LG.classify(win, baseline_mean=base) == LG.LR_TRANSIENT
    assert LG.should_kill(win, baseline_mean=base) is False


def test_synthetic_rise_then_fall_is_not_a_fault():
    """构造版（不依赖产物）：先冲高再回落 ⇒ 不是故障。"""
    series = [5.9, 6.1, 5.2, 4.6, 4.1]
    assert LG.classify(series, baseline_mean=4.5) != LG.MISALIGNED
    assert LG.should_kill(series, baseline_mean=4.5) is False


def test_lower_lr_arm_is_never_a_fault():
    """真实 ``lr=1e-4`` 轨迹（没冲高、单调回落）也不许杀。"""
    win = _arm(1e-4)["window50"]
    assert LG.should_kill(win, baseline_mean=_baseline()) is False


def test_a_single_window_is_never_a_fault_even_when_it_looks_alarming():
    """**一个窗口看不出是暂态还是故障** —— 所以单点一律不杀。

    这条是行为层面的核心修正：旧规则的全部信息量就是第 50 步那一个数。
    连 6.98（真错位的量级）单点出现也不杀，因为「等下一个窗口」的代价远小于误杀。
    """
    base = _baseline()
    for one in ([5.3386], [LG.ID_MISMATCH_ORDER], [99.0]):
        assert LG.classify(one, baseline_mean=base) == LG.UNDECIDED, one
        assert LG.should_kill(one, baseline_mean=base) is False, one
    assert LG.should_kill([6.98, 6.9], baseline_mean=base) is False, "两个窗口也还不够"


def test_id_space_misalignment_is_flagged():
    """id 空间错位：量级 6.98、且**从头到尾没接近过基线** ⇒ 必须杀。"""
    base = _baseline()
    flat = [LG.ID_MISMATCH_ORDER] * 4
    slow = [6.98, 6.90, 6.83, 6.79]          # 在降，但始终离基线 2 nat 以上
    for series in (flat, slow):
        assert LG.classify(series, baseline_mean=base) == LG.MISALIGNED, series
        assert LG.should_kill(series, baseline_mean=base) is True, series


def test_the_threshold_is_bracketed_by_two_measured_numbers():
    """门槛必须被**实测数**夹住，而不是拍出来的。

    上界 = 错位量级与基线的差（6.98 − 4.7588 = 2.2212）；下界 = 实测最大超调
    （峰值 5.434 − 4.7588 = 0.6752，取**所有窗口**的最大值，不是只取首窗）。
    1.5 落在两者之间，且两侧各留 2 倍 / 1.4 倍余量。
    """
    probe = _probe()
    base = probe["baseline"]["mean_over_batches"]
    overshoot = max(max(a["window50"]) for a in probe["arms"]) - base
    misalign_gap = probe["id_mismatch_log"] - base
    assert overshoot < LG.MISALIGN_GAP_NAT < misalign_gap, (
        f"门槛没被夹住：超调 {overshoot:.3f} < {LG.MISALIGN_GAP_NAT} < 错位 {misalign_gap:.3f}"
    )
    assert overshoot * 2 < LG.MISALIGN_GAP_NAT, "离暂态一侧没有 2 倍余量"
    assert LG.MISALIGN_GAP_NAT * 1.4 < misalign_gap, "离错位一侧没有 1.4 倍余量"


def test_verdict_does_not_flip_between_the_two_baseline_statistics():
    """基线用「多批均值」还是「单批首值」，结论都不许变。

    产物自己写着 ``mean_over_batches 才是起始水平；first_batch 只是那一批的运气``。
    判据既然只用**相对**量，就应当对这个选择稳健；不稳健就说明门槛太窄。
    """
    probe = _probe()
    for stat in ("mean_over_batches", "first_batch"):
        base = probe["baseline"][stat]
        for arm in probe["arms"]:
            assert LG.should_kill(arm["window50"], baseline_mean=base) is False, (stat, arm["lr"])
        assert LG.should_kill([LG.ID_MISMATCH_ORDER] * 4, baseline_mean=base) is True, stat


def test_boundary_is_inclusive_at_the_gap():
    """边界行为写死：差值恰好等于门槛就算错位，略小一点就不算。"""
    base = 4.0
    at = [base + LG.MISALIGN_GAP_NAT] * 3
    below = [base + LG.MISALIGN_GAP_NAT - 0.01] * 3
    assert LG.classify(at, baseline_mean=base) == LG.MISALIGNED
    assert LG.classify(below, baseline_mean=base) != LG.MISALIGNED


def test_describe_reports_the_numbers_behind_the_verdict():
    """日志里要能复算：``describe`` 必须把峰值/谷值/末窗一起给出来。"""
    d = LG.describe([5.9, 6.1, 4.1], baseline_mean=4.5)
    assert d["verdict"] == LG.LR_TRANSIENT and d["kill"] is False
    assert d["peak_gap"] == pytest.approx(1.6) and d["trough_gap"] == pytest.approx(-0.4)
    assert d["n_windows"] == 3 and d["last_window"] == pytest.approx(4.1)
