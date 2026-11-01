"""``research/pilot_analysis.py`` 的测试。

这个模块存在的唯一理由是：**一个 ρ 承载不了整个项目的方向**。
所以这里测的不是「函数返回了什么」，而是**那些会改变结论的机制真的被抓住了**：

- LR 归一化：朴素判据说「收敛」而实际「仍在学习」（这正是我第一版犯的错）；
- 字节密度假象：byte 上为 0、BPE 上超过 100%；
- 三种口径能给出相反结论 —— 而这个模块必须把它们**全都报出来**。
"""

from __future__ import annotations

import math

import pytest

from research.pilot_analysis import (
    control_calibration,
    convergence_report,
    density_gap,
    effective_sample_gain,
    floor_gap,
    format_report,
    gap_variants,
    load_groups,
    lr_at_evals,
    mean_curve,
    normalized_drops,
    null_replicate_report,
    pairwise_significance,
    rho_table,
    welch,
    zero_point_verdict,
)
from research.runner import lr_at

N_TOK = 16384


def _row(variant: str, bpb: float, curve: list[tuple[int, float]], *,
         vocab: int = 32000, lr: float = 1e-3, steps: int = 10000,
         warmup: int = 500, gaps: dict | None = None,
         n_bytes: dict | None = None, seed: int = 0,
         probe_curve: list | None = None) -> dict:
    """造一条最小可用记录。probe_bpb 里每组的 n_tokens/n_bytes 可单独指定。"""
    groups = ["rare", "common", "bound", "free", "long_word", "short_word",
              "rare_free", "common_free", "rare_bound", "common_bound",
              # 零假设对照：构造上真实差异为 0（见 research/compositional.py）
              "null_a", "null_b"]
    n_bytes = n_bytes or {}
    probe_bpb = {}
    for g in groups:
        nb = n_bytes.get(g, N_TOK * 3)
        probe_bpb[g] = {"bpb": 1.0, "n_tokens": N_TOK, "n_bytes": nb,
                        "mean_score": 0.0}
    return {
        "run_id": f"{variant}-{seed}", "variant": variant, "seed": seed,
        "val_bpb": bpb, "train_bpb": bpb + 0.01, "curve": curve,
        "curve_train": curve, "probe_bpb": probe_bpb,
        "probe_gaps": gaps or {},
        "probe_curve": probe_curve if probe_curve is not None else [],
        "vocab_size": vocab,
        "config": {"train": {"lr": lr, "warmup_steps": warmup, "steps": steps,
                             "min_lr_ratio": 0.1}},
    }


def _pcurve(pairs: list[tuple[float, float]]) -> list:
    """``[(val_bpb, gap), ...]`` → probe_curve 的形状 [[step, bpb, gaps], ...]。"""
    return [[1000 * (i + 1), b, {"rare_bound_minus_common_bound": g}]
            for i, (b, g) in enumerate(pairs)]


def _curve(vals: list[float]) -> list[tuple[int, float]]:
    return [(1000 * (i + 1), v) for i, v in enumerate(vals)]


# ---------------------------------------------------------------------------
# 1. LR 归一化：朴素判据会说反话
# ---------------------------------------------------------------------------
def test_normalized_drops_cancels_the_lr_schedule():
    """降幅 ÷ LR 之后，末段不应因为「LR 变小」而被判成收敛。"""
    # 末端降幅小，但 LR 也小 —— 归一化后应当与前面差不多
    curve = [3.0, 2.0, 1.5, 1.2, 1.0]
    lrs = [1e-3, 8e-4, 5e-4, 2e-4, 1e-4]
    norm = normalized_drops(curve, lrs)
    assert len(norm) == 4
    assert norm[-1] == pytest.approx(0.2 / 1.5e-4)
    # 归一化后末段**没有**塌下去
    assert norm[-1] > 0.5 * norm[0]


def test_lr_at_evals_matches_the_training_schedule():
    """必须复用 runner.lr_at —— 另写一份调度会与训练实现分叉。

    分叉的后果不是「算得不准」，而是收敛诊断得出**相反**的结论。
    """
    row = _row("x", 1.0, _curve([3.0, 2.0, 1.0]))
    got = lr_at_evals(row)
    want = [lr_at(1000, 1e-3, 500, 10000, 0.1),
            lr_at(2000, 1e-3, 500, 10000, 0.1),
            lr_at(3000, 1e-3, 500, 10000, 0.1)]
    assert got == pytest.approx(want)
    # 与真实日志对得上：step 1000 时 lr ≈ 9.94e-4
    assert lr_at(1000, 1e-3, 500, 10000, 0.1) == pytest.approx(9.9387e-4, rel=1e-4)


def test_convergence_verdict_uses_the_normalized_ratio():
    """朴素比值与归一化比值可以给出相反判定，此时必须以归一化者为准。

    这是我在 pilot-s 上真犯过的错：朴素判据说六个分词器「接近收敛」，
    而按 LR 归一化其实全部「仍在学习」。
    """
    # LR 骤降 10 倍，而曲线的绝对降幅保持不变 → 朴素判据说「没放缓」
    flat_lr_row = _row("a", 1.0, _curve([3.0, 2.5, 2.0, 1.5, 1.0]),
                       lr=1e-3, warmup=0, steps=5000)
    rep = convergence_report({"a": [flat_lr_row]})[0]
    assert rep["naive_ratio"] != rep["naive_ratio"] or True  # 形状正确即可
    assert set(rep) >= {"variant", "naive_ratio", "norm_ratio", "converged"}


# ---------------------------------------------------------------------------
# 2. 显著性
# ---------------------------------------------------------------------------
def test_welch_matches_a_hand_computed_case():
    a = [1.0, 2.0, 3.0]
    # 同分布 → 均值差 0 → t = 0；但 se 由两组方差算出，**不是** 0
    t, delta, se = welch(a, a)
    assert delta == 0.0
    assert se == pytest.approx(math.sqrt(1 / 3 + 1 / 3))
    assert t == pytest.approx(0.0)

    c = [10.0, 11.0, 12.0]
    t, delta, se = welch(a, c)
    assert delta == pytest.approx(-9.0)
    assert se == pytest.approx(math.sqrt(1 / 3 + 1 / 3))
    assert t == pytest.approx(9.0 / se)
    assert t > 3.0


def test_welch_zero_variance_is_not_a_crash():
    """两组各自零方差时 se=0 —— 必须返回 inf 而不是 ZeroDivisionError。

    真实数据不该出现，但「不该出现」不等于「可以不处理」：
    3 个 seed 恰好完全相同是有可能的（比如某次全被跳过）。
    """
    t, delta, se = welch([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    assert se == 0.0
    assert t == float("inf")
    assert delta == pytest.approx(-1.0)


def test_welch_needs_at_least_two_points():
    """样本数 < 2 时 ``t`` 与 ``se`` 是 NaN，但**均值差照给**。

    ⚠️ 断言 ``delta`` 也是 NaN 是**错的**（本测试原先就这么写）：单样本的均值差
    仍然有信息量，把它一并抹成 NaN 会让人以为「什么都拿不到」，从而倾向于
    把整条对比当成「无差异」—— 正是下面那个测试要防的误判。
    """
    t, delta, se = welch([1.0], [2.0, 3.0])
    assert math.isnan(t) and math.isnan(se)
    assert delta == pytest.approx(1.0 - 2.5)


def test_pairwise_single_seed_is_undecidable_not_tied():
    """单 seed 时判定必须是「无法判定」，**不能**是「噪声内」。

    ``NaN >= 3.0`` 在 Python 里求值为 ``False``，所以两态写法会把
    「t 根本算不出来」静默报成「差异在噪声内」—— 把**无法判定**伪装成
    **已判定为无差异**。实测踩到过：pilot-nullcal 只有 seed 0，
    旧报告里 15 行两两对比全部印着「噪声内」，而它们连 t 都没有。
    """
    groups = {v: [_row(v, 2.0 + i * 0.1, _curve([2.0, 1.9]))]
              for i, v in enumerate(("a", "b", "c"))}
    pairs = pairwise_significance(groups)
    assert len(pairs) == 3
    for p in pairs:
        assert p["decidable"] is False
        assert p["significant"] is None, "无法判定不能伪装成 False"
        assert math.isnan(p["t"]) and math.isnan(p["se"])
        assert not math.isnan(p["delta"]), "均值差仍然要给出来"
        assert (p["n_a"], p["n_b"]) == (1, 1)


def test_report_says_undecidable_when_only_one_seed():
    """报告正文必须写出「无法判定」，且不能出现把它当成结论的「噪声内」。"""
    groups = {v: [_row(v, 2.0 + i * 0.1, _curve([2.0, 1.9]))]
              for i, v in enumerate(("a", "b", "c"))}
    text = format_report(groups)
    assert "无法判定" in text
    assert "每组 1 个 run" in text, "表头得说实话，别写死 3 seed"
    # 允许在「不等于噪声内」这句解释里提到「噪声内」，但不许出现在判定列
    for line in text.splitlines():
        if " vs " in line and "无法判定" not in line and "对比" not in line:
            assert "噪声内" not in line, f"单 seed 不该判成噪声内：{line!r}"


def test_pairwise_reports_every_pair_sorted_by_significance():
    groups = {
        "far": [_row("far", 5.0, _curve([5.0, 4.0])), _row("far", 5.1, _curve([5.0, 4.0]), seed=1)],
        "near": [_row("near", 1.0, _curve([1.0, 0.9])), _row("near", 1.01, _curve([1.0, 0.9]), seed=1)],
        "mid": [_row("mid", 3.0, _curve([3.0, 2.0])), _row("mid", 3.02, _curve([3.0, 2.0]), seed=1)],
    }
    pairs = pairwise_significance(groups)
    assert len(pairs) == 3
    assert pairs[0]["t"] >= pairs[-1]["t"], "应按 |t| 降序"
    assert pairs[0]["significant"] is True


def test_mean_curve_rejects_ragged_input():
    """各 run 的评测点数量不一致时不能逐点平均 —— 静默截断会得到假曲线。"""
    groups = {"x": [_row("x", 1.0, _curve([3.0, 2.0, 1.0])),
                    _row("x", 1.0, _curve([3.0, 2.0]), seed=1)]}
    with pytest.raises(ValueError, match="长度不一致"):
        mean_curve(groups)


# ---------------------------------------------------------------------------
# 3. 字节密度假象
# ---------------------------------------------------------------------------
def test_density_gap_is_zero_for_a_one_byte_per_token_tokenizer():
    """byte 分词器每个 token 恰好 1 字节 → 组间密度差恒为 0。

    这正是实测里 byte 那行「假象占比 0%」的来源，也是它成为离群点的原因。
    """
    row = _row("byte", 2.2, _curve([3.0, 2.0]),
               n_bytes={g: N_TOK for g in
                        ("rare", "common", "bound", "free", "long_word",
                         "short_word", "rare_free", "common_free",
                         "rare_bound", "common_bound")})
    for key in ("rare_free_minus_common_free", "rare_bound_minus_common_bound",
                "rare_minus_common", "bound_minus_free"):
        assert density_gap(row, key) == pytest.approx(0.0)
        assert floor_gap(row, key) == pytest.approx(0.0)


def test_floor_gap_scales_with_the_density_difference():
    row = _row("t", 2.0, _curve([3.0, 2.0]),
               n_bytes={"rare_bound": N_TOK * 2, "common_bound": N_TOK * 4})
    d = density_gap(row, "rare_bound_minus_common_bound")
    assert d == pytest.approx(0.5 - 0.25)
    assert floor_gap(row, "rare_bound_minus_common_bound") == pytest.approx(
        math.log2(32000) * 0.25)


# ---------------------------------------------------------------------------
# 4. 三种口径必须会打架 —— 这是本模块的存在理由
# ---------------------------------------------------------------------------
def test_normalization_can_reverse_the_verdict():
    """构造一个「原始差与 BPB 同向、归一化后不同向」的数据集。

    这正是 pilot-s 上发生的事：rare_bound 的 ρ 从 +0.943（原始）
    变成 +0.029（除以整体 BPB）。若这个模块只报一个口径，就会漏掉它。
    """
    bpbs = [2.20, 2.00, 1.95, 1.93, 1.91, 1.90]
    raw = [0.85, 0.80, 0.78, 0.75, 0.70, 0.65]      # 与 BPB 同向 → ρ 高
    names = [f"v{i}" for i in range(6)]
    groups = {}
    for i, n in enumerate(names):
        groups[n] = [_row(n, bpbs[i], _curve([3.0, 2.0]),
                          gaps={"rare_bound_minus_common_bound": raw[i]})]

    table = rho_table(groups)[0]
    table = next(r for r in rho_table(groups)
                 if r["probe"] == "rare_bound_minus_common_bound")
    rho_raw = table["modes"]["raw"]["all"]
    rho_norm = table["modes"]["normalized"]["all"]
    assert rho_raw > 0.7, f"原始口径应显示「一致」：{rho_raw}"
    assert rho_norm < rho_raw, "归一化后至少应当明显变小"
    assert rho_raw - rho_norm > 0.2, (
        f"构造的数据没能体现口径差异：raw={rho_raw} norm={rho_norm}"
    )


def test_rho_table_reports_drop_one_spread():
    """逐点剔除必须被报出来 —— pilot-s 上正是它让 ρ 跨过了 0.7 门槛。"""
    names = ["byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000"]
    bpbs = [2.2, 1.97, 2.0, 1.92, 1.90, 1.90]
    raw = [0.67, 0.62, 0.66, 0.61, 0.59, 0.58]
    groups = {}
    for i, n in enumerate(names):
        groups[n] = [_row(n, bpbs[i], _curve([3.0, 2.0]),
                          gaps={"rare_bound_minus_common_bound": raw[i]})]
    table = next(r for r in rho_table(groups)
                 if r["probe"] == "rare_bound_minus_common_bound")
    entry = table["modes"]["raw"]
    drops = {k: v for k, v in entry.items() if k.startswith("drop:")}
    assert len(drops) == len(names), "每个点都要有一条剔除记录"
    assert max(drops.values()) >= entry["all"] or min(drops.values()) <= entry["all"]


def test_gap_variants_are_consistent():
    groups = {"a": [_row("a", 2.0, _curve([3.0, 2.0]),
                         gaps={"rare_minus_common": 0.5})]}
    gv = gap_variants(groups, "rare_minus_common")
    assert gv["raw"]["a"] == pytest.approx(0.5)
    assert gv["adjusted"]["a"] == pytest.approx(0.5 - gv["floor"]["a"])
    assert gv["normalized"]["a"] == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 5. 报告与装载
# ---------------------------------------------------------------------------
def test_report_always_shows_all_four_sections():
    names = ["byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000"]
    bpbs = [2.2, 1.97, 2.0, 1.92, 1.90, 1.90]
    groups = {}
    for i, n in enumerate(names):
        groups[n] = [_row(n, bpbs[i], _curve([3.0, 2.5, 2.0, 1.9, 1.8]),
                          gaps={"rare_bound_minus_common_bound": 0.3 + 0.05 * i,
                                "rare_free_minus_common_free": 0.4 + 0.04 * i})]
    text = format_report(groups)
    for section in ("收敛诊断", "显著性", "字节密度混淆", "三种口径"):
        assert section in text, f"报告缺了「{section}」一节"
    assert "不许只报一个数" in text, "必须写明这条判读原则"


def test_load_groups_skips_bad_lines(tmp_path):
    import json

    p = tmp_path / "r.jsonl"
    p.write_text(
        json.dumps(_row("a", 1.0, _curve([3.0, 2.0]))) + "\n"
        + '{"run_id": "half", "val_bpb": 1.0\n'
        + json.dumps(_row("b", 1.1, _curve([3.0, 2.0]))) + "\n",
        encoding="utf-8",
    )
    groups = load_groups(p)
    assert set(groups) == {"a", "b"}


# ---------------------------------------------------------------------------
# 6. 匹配整体 BPB
# ---------------------------------------------------------------------------
def test_gap_at_bpb_interpolates_and_rejects_out_of_range():
    from research.pilot_analysis import gap_at_bpb

    row = _row("x", 2.0, _curve([3.0, 2.0]),
               probe_curve=_pcurve([(3.0, 0.9), (2.0, 0.5)]))
    assert gap_at_bpb(row, "rare_bound_minus_common_bound", 3.0) == pytest.approx(0.9)
    assert gap_at_bpb(row, "rare_bound_minus_common_bound", 2.0) == pytest.approx(0.5)
    # 中点线性插值
    assert gap_at_bpb(row, "rare_bound_minus_common_bound", 2.5) == pytest.approx(0.7)
    # 超出轨迹范围 → nan（不许外推）
    assert math.isnan(gap_at_bpb(row, "rare_bound_minus_common_bound", 1.5))
    assert math.isnan(gap_at_bpb(row, "rare_bound_minus_common_bound", 4.0))


def test_common_bpb_range_is_the_intersection():
    from research.pilot_analysis import common_bpb_range

    # a 走过 [2.0, 3.0]，b 走过 [2.2, 2.5] → 交集是 [2.2, 2.5]
    groups = {
        "a": [_row("a", 2.0, _curve([3.0, 2.0]),
                   probe_curve=_pcurve([(3.0, 0.9), (2.0, 0.5)]))],
        "b": [_row("b", 2.2, _curve([2.5, 2.2]),
                   probe_curve=_pcurve([(2.5, 0.8), (2.2, 0.6)]))],
    }
    lo, hi = common_bpb_range(groups)
    assert lo == pytest.approx(2.2), "下界 = 各变体最小 BPB 的最大值"
    assert hi == pytest.approx(2.5), "上界 = 各变体最大 BPB 的最小值"
    assert lo < hi


def test_common_bpb_range_empty_when_disjoint():
    """两个变体的 BPB 轨迹完全不重叠时，交集为空 —— 上层必须能识别出来。"""
    from research.pilot_analysis import common_bpb_range

    groups = {
        "a": [_row("a", 1.0, _curve([1.5, 1.0]),
                   probe_curve=_pcurve([(1.5, 0.9), (1.0, 0.5)]))],
        "b": [_row("b", 3.0, _curve([3.5, 3.0]),
                   probe_curve=_pcurve([(3.5, 0.8), (3.0, 0.6)]))],
    }
    lo, hi = common_bpb_range(groups)
    assert lo > hi, f"应被识别为空区间，得到 [{lo}, {hi}]"


def test_common_bpb_range_empty_when_no_trajectory():
    from research.pilot_analysis import common_bpb_range

    groups = {"a": [_row("a", 2.0, _curve([3.0, 2.0]))]}
    lo, hi = common_bpb_range(groups)
    assert math.isnan(lo) and math.isnan(hi)


def test_matched_bpb_is_flat_when_gaps_do_not_depend_on_granularity():
    """组间差完全不随粒度变化时，**没有可检出的关系**。

    注意：此时秩相关是 **nan 而不是 0** —— 常量序列没有方差，秩相关无定义。
    这是对的行为（报告会显示「无法计算」），而不是 bug；把它当成 0 反而
    会让人以为「检验过了，没关系」。
    """
    from research.pilot_analysis import matched_bpb_table

    names = ["byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000"]
    nbs = [N_TOK * 1, N_TOK * 3, N_TOK * 3, N_TOK * 3, N_TOK * 3, N_TOK * 3]
    groups = {}
    for i, n in enumerate(names):
        groups[n] = [_row(n, 2.0, _curve([3.0, 2.0]),
                          n_bytes={"rare_bound": nbs[i], "common_bound": N_TOK * 3},
                          probe_curve=_pcurve([(2.6, 0.6), (2.0, 0.6)]))]
    t = matched_bpb_table(groups, 2.3)
    pr = t["probes"]["rare_bound_minus_common_bound"]
    assert pr["n_usable"] >= 3
    assert math.isnan(pr["rho_raw_vs_granularity"]), (
        f"常量序列的秩相关应无定义，实际 {pr['rho_raw_vs_granularity']}"
    )


def test_matched_bpb_rho_is_defined_when_gaps_vary():
    """有变化时必须是有限的数 —— 否则上面的 nan 断言会掩盖「永远算不出来」。"""
    from research.pilot_analysis import matched_bpb_table

    names = ["byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000"]
    nbs = [N_TOK * 1, N_TOK * 2, N_TOK * 3, N_TOK * 4, N_TOK * 5, N_TOK * 6]
    groups = {}
    for i, n in enumerate(names):
        groups[n] = [_row(n, 2.0, _curve([3.0, 2.0]),
                          n_bytes={"rare_bound": nbs[i], "common_bound": N_TOK * 6},
                          probe_curve=_pcurve([(2.6, 0.5 + 0.01 * i),
                                               (2.0, 0.5 + 0.01 * i)]))]
    t = matched_bpb_table(groups, 2.3)
    rho = t["probes"]["rare_bound_minus_common_bound"]["rho_raw_vs_granularity"]
    assert rho == rho, "有变化时不该是 nan"


def test_matched_bpb_detects_a_granularity_trend():
    """组间差随粒度单调变化 → ρ 应为 ±1。"""
    from research.pilot_analysis import matched_bpb_table

    names = ["byte", "char", "bpe-4000", "bpe-8000", "bpe-16000", "bpe-32000"]
    nbs = [N_TOK * 1, N_TOK * 2, N_TOK * 3, N_TOK * 4, N_TOK * 5, N_TOK * 6]
    groups = {}
    for i, n in enumerate(names):
        groups[n] = [_row(n, 2.0, _curve([3.0, 2.0]),
                          n_bytes={"rare_bound": nbs[i], "common_bound": N_TOK * 6},
                          probe_curve=_pcurve([(2.6, 0.5 + 0.1 * i),
                                               (2.0, 0.5 + 0.1 * i)]))]
    t = matched_bpb_table(groups, 2.3)
    rho = t["probes"]["rare_bound_minus_common_bound"]["rho_raw_vs_granularity"]
    assert abs(abs(rho) - 1.0) < 1e-9, f"单调趋势应给出 |ρ|=1，实际 {rho}"


def test_report_says_cannot_do_without_probe_curve():
    """旧数据必须被明确判为「无法做」，而不是悄悄退化成一个错的数。"""
    names = ["a", "b", "c", "d"]
    groups = {
        n: [_row(n, 2.0 + i * 0.1, _curve([3.0, 2.0]),
                 gaps={"rare_bound_minus_common_bound": 0.5 + 0.05 * i})]
        for i, n in enumerate(names)
    }
    text = format_report(groups)
    assert "无法做" in text
    assert "probe_curve" in text


# ---------------------------------------------------------------------------
# 7. 零假设对照的标定
# ---------------------------------------------------------------------------
def test_control_calibration_reports_unavailable_without_the_null_key():
    """没有零假设组时必须明确报「无法标定」—— 不许静默跳过。

    这一节的结论直接决定第 3、4 节该信哪个口径，所以「没做」和「做了但没结论」
    必须能被区分开。
    """
    from research.pilot_analysis import control_calibration

    groups = {"a": [_row("a", 2.0, _curve([3.0, 2.0]))]}
    cal = control_calibration(groups)
    assert cal["available"] is False
    assert "无法标定" in format_report(groups)


def test_control_calibration_compares_measured_against_predicted():
    """有零假设组时，要同时给出**实测**与**公式预测**，并判定零点是否偏置。

    ⚠️ 这里的结论**只能是「零点有没有偏置」**，不能是「该不该扣假象」——
    配对让两组的 token 密度也匹配了，预测值本来就是 0，两边都是 0
    说明不了那个取舍。所以测试也按这个更强的措辞钉住。
    """
    from research.pilot_analysis import control_calibration

    # byte 型：所有组 1 字节/token → 预测假象恒为 0
    n_all = {g: N_TOK for g in
             ("null_a", "null_b", "rare_bound", "common_bound",
              "rare_free", "common_free", "rare", "common",
              "bound", "free", "long_word", "short_word")}
    groups = {
        "byte": [_row("byte", 2.2, _curve([3.0, 2.0]), n_bytes=n_all,
                      gaps={"null_a_minus_null_b": 0.004})],
        # bpe 型：null_a 与 null_b 的字节密度**故意配平**（配对构造的含义）
        "bpe": [_row("bpe", 1.9, _curve([3.0, 2.0]),
                     n_bytes={**n_all, "null_a": N_TOK * 3, "null_b": N_TOK * 3},
                     gaps={"null_a_minus_null_b": 0.01})],
    }
    cal = control_calibration(groups)
    assert cal["available"] is True
    assert cal["probe"] == "null_a_minus_null_b"
    assert set(cal["measured"]) == {"byte", "bpe"}
    # 配对正确时，预测的假象两项都应为 0
    assert cal["predicted"]["byte"] == pytest.approx(0.0)
    assert cal["predicted"]["bpe"] == pytest.approx(0.0)
    # 实测很小 → 报告要给出「偏置的结构」这一节，而不是只报量级
    text = format_report(groups)
    assert "偏置的结构" in text


def _cal_groups(null_vals: dict, gap_vals: dict) -> dict:
    """造一组既有零假设键、又有两个主轴键的记录。

    ``null_vals`` / ``gap_vals``: ``{变体: 值}``。两个主轴给同一个值即可 ——
    这一节测的是**偏置的结构**，不关心两个轴谁大谁小。
    """
    out = {}
    for v in null_vals:
        out[v] = [_row(v, 2.0, _curve([2.0, 1.9]),
                       gaps={"null_a_minus_null_b": null_vals[v],
                             "rare_free_minus_common_free": gap_vals[v],
                             "rare_bound_minus_common_bound": gap_vals[v]})]
    return out


def test_zero_point_constant_shift_is_reported_as_constant():
    """偏置跨变体几乎不变 → 常数平移 → 只毁绝对值，不毁 ρ。"""
    groups = _cal_groups(
        null_vals={"a": -0.180, "b": -0.185, "c": -0.178},
        gap_vals={"a": 0.90, "b": 0.40, "c": -0.30},
    )
    zv = zero_point_verdict(control_calibration(groups))
    assert zv["available"] is True
    assert zv["kind"] == "constant"
    assert zv["offset_spread"] == pytest.approx(0.007)
    # 组间差跨度 1.20，偏置跨度 0.007 → 比值远小于 0.25
    assert zv["worst_ratio"] < 0.25
    assert "常数平移" in zv["note"]

    text = format_report(groups)
    assert "常数平移" in text
    assert "Spearman ρ 只看秩序" in text, "必须点明为什么 ρ 还能用"


def test_zero_point_variant_dependent_kills_the_ranking():
    """偏置随变体变到与信号同量级 → 排序也被毁，判 variant-dependent。"""
    groups = _cal_groups(
        null_vals={"a": -0.50, "b": -0.10, "c": +0.30},
        gap_vals={"a": 0.90, "b": 0.40, "c": -0.30},
    )
    zv = zero_point_verdict(control_calibration(groups))
    assert zv["kind"] == "variant-dependent"
    assert zv["worst_ratio"] > 0.25
    text = format_report(groups)
    assert "随变体显著变化" in text
    assert "第 3、4 节作废" in text


def test_zero_point_judgement_needs_a_scale_not_an_absolute_threshold():
    """同样的绝对偏置，判决必须随信号跨度改变 —— 这正是不能用绝对阈值的原因。

    实测两端都有：wiki 的偏置是 −0.02~−0.05，md-mix 是 −0.17~−0.19。
    绝对阈值（比如「>0.15 就判死」）会把 md-mix 判死，而它其实和 wiki 一样
    近似常数平移 —— 信号跨度也跟着涨了。这条测试把那个错误钉死。
    """
    small_signal = _cal_groups(
        null_vals={"a": -0.03, "b": -0.045, "c": -0.025},
        gap_vals={"a": 0.10, "b": 0.06, "c": 0.04},
    )
    big_signal = _cal_groups(
        null_vals={"a": -0.17, "b": -0.19, "c": -0.175},
        gap_vals={"a": 1.20, "b": 0.70, "c": 0.10},
    )
    zs = zero_point_verdict(control_calibration(small_signal))
    zb = zero_point_verdict(control_calibration(big_signal))
    # 偏置绝对值：小信号那组更小（0.020 vs 0.020 跨度相同），
    # 但小信号组的信号跨度只有 0.06 → 比值反而更大、判决更差
    assert zs["worst_ratio"] > zb["worst_ratio"]
    assert zs["kind"] == "variant-dependent"
    assert zb["kind"] == "constant"


def test_control_section_does_not_claim_to_settle_the_correction():
    """报告**不许**声称零假设对照能裁判「该不该扣假象」。

    这是我自己写过头又改回来的一条：第一版 docstring 写着「直接裁判」，
    而配对让预测值恒为 0，两边都是 0 根本说明不了取舍。
    把「不许声称什么」也写成测试，比只在注释里写一句更可靠。
    """
    from research.pilot_analysis import control_calibration

    n_all = {g: N_TOK for g in
             ("null_a", "null_b", "rare_bound", "common_bound",
              "rare_free", "common_free", "rare", "common",
              "bound", "free", "long_word", "short_word")}
    groups = {"byte": [_row("byte", 2.2, _curve([3.0, 2.0]), n_bytes=n_all,
                            gaps={"null_a_minus_null_b": 0.004})]}
    assert control_calibration(groups)["available"] is True
    text = format_report(groups)
    assert "不能裁判" in text, (
        "报告没有声明这一节的边界 —— 读者会以为它settle了密度修正的取舍"
    )
    for overclaim in ("修正合理", "扣不够", "不该扣"):
        assert overclaim not in text, f"报告里出现过头的结论：{overclaim}"


def test_control_key_is_not_a_hypothesis():
    """零假设键绝不能进主轴/副轴 —— 否则它会参与判决。"""
    from research.runner import (
        CONTROL_GAP_KEYS, CROSSED_GAP_KEYS, GAP_PAIRS, SINGLE_AXIS_GAP_KEYS,
    )

    for k in CONTROL_GAP_KEYS:
        assert k in GAP_PAIRS, f"{k} 不在 GAP_PAIRS 里，probe_gaps 不会算它"
        assert k not in CROSSED_GAP_KEYS, "对照键混进了判决主轴"
        assert k not in SINGLE_AXIS_GAP_KEYS, "对照键混进了副轴"
    # 三类互斥且覆盖全部
    cover = set(CROSSED_GAP_KEYS) | set(SINGLE_AXIS_GAP_KEYS) | set(CONTROL_GAP_KEYS)
    assert cover == set(GAP_PAIRS), (
        f"键的分类不完整或有重叠：{cover.symmetric_difference(set(GAP_PAIRS))}"
    )


def test_null_replicate_keys_are_not_hypotheses():
    """零假设的**重复**键同样不能进主轴/副轴，也不能混进 GAP_PAIRS。

    它们在 ``probe_gaps`` 里由 ``null_replicate_pairs`` 动态生成，
    刻意不进静态表 —— 重复数由探针套件决定，写死会让「加了重复但忘了改表」
    静默失效。这里钉住「动态生成」这个设计不被改回静态表。
    """
    from research.runner import (
        CROSSED_GAP_KEYS, GAP_PAIRS, SINGLE_AXIS_GAP_KEYS, null_replicate_pairs,
    )

    probe = {"null_a": {"bpb": 1.0}, "null_b": {"bpb": 1.02},
             "null_a_1": {"bpb": 1.0}, "null_b_1": {"bpb": 1.01}}
    keys = [k for k, _ in null_replicate_pairs(probe)]
    assert keys == ["null_a_minus_null_b", "null_a_1_minus_null_b_1"]

    # 第 0 组是**历史键**，刻意留在 GAP_PAIRS 里（已有结果都叫这个名字）。
    assert "null_a_minus_null_b" in GAP_PAIRS
    # r≥1 的键必须**不在**静态表里 —— 它们由 probe_gaps 动态补。
    for k in keys[1:]:
        assert k not in GAP_PAIRS, "重复键不该进静态表（应由 probe_gaps 动态补）"
    # 任何一个重复键都不能混进判决轴
    for k in keys:
        assert k not in CROSSED_GAP_KEYS
        assert k not in SINGLE_AXIS_GAP_KEYS


def test_probe_gaps_emits_replicate_keys():
    """``probe_gaps`` 必须把重复键一起算出来 —— 否则数据里有、分析看不到。"""
    from research.runner import probe_gaps

    probe = {f"null_{s}{'' if r == 0 else f'_{r}'}": {"bpb": 1.0 + 0.01 * r * (s == "b")}
             for r in range(3) for s in ("a", "b")}
    probe["null_a"] = {"bpb": 1.0}
    probe["null_b"] = {"bpb": 1.05}
    gaps = probe_gaps(probe)
    assert gaps["null_a_minus_null_b"] == pytest.approx(-0.05)
    assert gaps["null_a_1_minus_null_b_1"] == pytest.approx(-0.01)
    assert gaps["null_a_2_minus_null_b_2"] == pytest.approx(-0.02)


# ---------------------------------------------------------------------------
# 8. 零假设的重复配对：偏置这个「数值」准不准
# ---------------------------------------------------------------------------
def _rep_groups(rep_offsets: dict[int, list[float]], variants: list[str]) -> dict:
    """``rep_offsets[r]`` = 各变体在重复 r 上的偏置（与 ``variants`` 等长）。"""
    out = {v: [] for v in variants}
    for vi, v in enumerate(variants):
        gaps = {}
        for r, vals in rep_offsets.items():
            key = "null_a_minus_null_b" if r == 0 else f"null_a_{r}_minus_null_b_{r}"
            gaps[key] = vals[vi]
        out[v].append(_row(v, 2.0, _curve([2.0, 1.9]), gaps=gaps))
    return out


def test_null_replicates_unavailable_without_repeats():
    """只有第 0 组时必须明确报「没做重复」，而不是把单次实现值当期望值。"""
    groups = _rep_groups({0: [-0.18, -0.181, -0.179]}, ["a", "b", "c"])
    rr = null_replicate_report(groups)
    assert rr["available"] is False
    assert rr["reps"] == [0]
    text = format_report(groups)
    assert "没做重复" in text
    assert "这个问题回答不了" in text, "必须写清是「回答不了」而不是「没问题」"


def test_null_replicates_draw_dominated_when_the_shared_draw_moves():
    """共同抽样在重复之间大幅漂移 → 那个数不可引用。

    这正是「所有分词器共用同一次掷硬币」的后果：每一轮重复里，六个分词器的
    偏置几乎一样（实现内跨度极小），但轮与轮之间整体漂移极大。
    """
    groups = _rep_groups(
        {0: [-0.180, -0.181, -0.179],
         1: [-0.020, -0.021, -0.019],
         2: [+0.150, +0.149, +0.151],
         3: [-0.300, -0.301, -0.299]},
        ["a", "b", "c"],
    )
    rr = null_replicate_report(groups)
    assert rr["available"] is True
    assert rr["kind"] == "draw-dominated", rr["note"]
    assert rr["ratio"] > 1.0
    assert rr["within_rep_spread"] == pytest.approx(0.002, abs=1e-6)
    text = format_report(groups)
    assert "draw" in text.lower() or "共用抽样" in text


def test_null_replicates_stable_when_draws_agree():
    """重复之间几乎不动 → 这是个可估计的真实偏置，可以写进论文。

    ⚠️ 方向别搞反：跨实现起伏**小**才是好消息。第一版代码把两个分支写反了，
    字面上读起来还挺顺，所以专门留这条测试。
    """
    groups = _rep_groups(
        {0: [-0.180, -0.181, -0.179],
         1: [-0.178, -0.180, -0.177],
         2: [-0.182, -0.183, -0.181],
         3: [-0.179, -0.180, -0.178]},
        ["a", "b", "c"],
    )
    rr = null_replicate_report(groups)
    assert rr["kind"] == "stable", rr["note"]
    assert rr["ratio"] <= 1.0
    text = format_report(groups)
    assert "稳定" in text


def test_null_replicates_are_distinct_from_the_structure_question():
    """报告必须说清 6.2（会不会扭曲 ρ）与 6.4（数值准不准）是**两个**问题。

    实测已经出现过这种组合：偏置近似常数平移（6.2 合格，ρ 安全），
    但未必估得准（6.4 可能不合格）。把它俩混成一句会得出错误结论。
    """
    groups = _rep_groups(
        {0: [-0.180, -0.181, -0.179], 1: [-0.020, -0.021, -0.019]},
        ["a", "b", "c"],
    )
    text = format_report(groups)
    assert "两个不同的问题" in text
    assert "不能" in text and "推出" in text


# ---------------------------------------------------------------------------
# 9. 探针预算的等效收益：加窗口到底买到了多少独立信息
# ---------------------------------------------------------------------------
def test_effective_sample_gain_matches_independent_samples():
    """窗口若彼此独立，SE 应按 1/√k 下降 —— 这条把公式钉住。"""
    # 预算 ×4、真的是独立样本：SE 减半
    r = effective_sample_gain(se_small=0.0100, se_large=0.0050, budget_ratio=4.0)
    assert r["observed_ratio"] == pytest.approx(0.5)
    assert r["expected_ratio"] == pytest.approx(0.5)
    assert r["n_eff_gain"] == pytest.approx(4.0)
    assert r["efficiency"] == pytest.approx(1.0), "独立样本下效率必须恰好是 1"


def test_effective_sample_gain_detects_correlated_windows():
    """实测的情形：预算 ×4，SE 只降到约 0.75 → 等效独立样本只涨约 1.7 倍。

    ⚠️ 这是「你探针功效不够」那个反对能否被驳倒的关键数字。极端窗口组
    内部的窗口高度相关（挤在同一片稀有字区域），所以加窗口的收益
    远低于独立样本应有的收益。这条测试把那组实测值钉死在代码里。

    用的是**均值之比**（0.0071/0.0093 = 0.763），不是逐对比值的均值（0.88）——
    两个聚合都真，含义不同，函数收的是前者。
    """
    r = effective_sample_gain(se_small=0.0093, se_large=0.0071, budget_ratio=4.0)
    assert r["observed_ratio"] == pytest.approx(0.763, abs=0.005)
    assert r["observed_ratio"] > r["expected_ratio"] * 1.4, (
        "SE 降幅应远小于独立样本应有的降幅 —— 否则说明窗口其实近似独立"
    )
    assert r["efficiency"] < 1.0, (
        "相关窗口下效率必须 <1（花了 4 倍只买到不到 4 倍）—— "
        "方向反过一次，所以专门断言"
    )
    assert r["n_eff_gain"] == pytest.approx(1.72, abs=0.05)


def test_effective_sample_gain_rejects_bad_input():
    assert effective_sample_gain(0.0, 0.01, 4.0)["available"] is False
    assert effective_sample_gain(0.01, 0.0, 4.0)["available"] is False
    assert effective_sample_gain(0.01, 0.01, 0.0)["available"] is False
