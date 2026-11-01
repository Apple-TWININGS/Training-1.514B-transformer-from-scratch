"""``research/aggregate.py`` 的 pilot 判决测试。

为什么这个文件重要
------------------
``pilot_verdict`` 的输出是**决定整个项目方向**的那句话：
「核心主张成立，继续投钱」还是「核心主张不成立，换方向」。
它此前**一条测试都没有**。

而且它原来只用单轴探针（只看稀有度、只看词长）作判决依据 —— 而那正是
审稿人最顺手的反驳入口：「细粒度分词在这些组劣势更小，只是因为它背下了
更多 n-gram，跟组合能力无关」。交叉组（先按 PMI 切自由组合/固定搭配，
再在每半内部取稀有/极端）就是为了堵死这句话而设计的，
所以它必须是**判决依据**。

本文件里最关键的一条是
:func:`test_crossed_gaps_decide_when_single_axis_disagrees`：
构造一份「单轴说主张已死、交叉说主张成立」的数据，
断言裁决跟着**交叉组**走。
"""

from __future__ import annotations

from research.aggregate import pilot_verdict

PRIMARY = ("rare_free_minus_common_free", "rare_bound_minus_common_bound")
SECONDARY = ("rare_minus_common", "bound_minus_free", "long_word_minus_short_word")


def _make(bpb: list[float], primary: list[float], secondary: list[float],
          names: list[str] | None = None, n_seed: int = 3) -> dict:
    """按「每个变体一条曲线」构造 groups。"""
    names = names or [f"tok-{i}" for i in range(len(bpb))]
    groups: dict[str, list[dict]] = {}
    for i, name in enumerate(names):
        gaps = {k: primary[i] for k in PRIMARY}
        gaps.update({k: secondary[i] for k in SECONDARY})
        groups[name] = [
            {"val_bpb": bpb[i], "probe_gaps": dict(gaps)} for _ in range(n_seed)
        ]
    return groups


def _text(groups: dict) -> str:
    return "\n".join(pilot_verdict(groups))


def test_fewer_than_three_variants_cannot_be_ranked():
    groups = _make([1.0, 2.0], [0.1, 0.2], [0.1, 0.2])
    text = _text(groups)
    assert "无法做排序比较" in text


def test_consistent_ranking_kills_the_claim():
    """BPB 与交叉组同向 → 核心主张不成立，且必须说「换方向而不是加算力」。"""
    n = 6
    # bpb 递减（越好越好），gap 同步递减 → ρ = +1
    groups = _make(
        bpb=[10.0 - i for i in range(n)],
        primary=[5.0 - i for i in range(n)],
        secondary=[5.0 - i for i in range(n)],
    )
    text = _text(groups)
    assert "核心主张不成立" in text
    assert "换方向" in text


def test_inconsistent_ranking_supports_the_claim():
    n = 6
    groups = _make(
        bpb=[10.0 - i for i in range(n)],
        primary=[float(i) for i in range(n)],       # 反向 → ρ = -1
        secondary=[float(i) for i in range(n)],
    )
    text = _text(groups)
    assert "核心发现成立" in text


def test_crossed_gaps_decide_when_single_axis_disagrees():
    """**本文件的核心断言。**

    单轴组说「两个排序一致」（主张已死），交叉组说「不一致」（主张成立）。
    裁决必须跟着**交叉组**走 —— 因为只有交叉组控制住了 n-gram 覆盖度。

    这条挡住的是一种会让整个项目走错方向的错误：拿一个能被一句话反驳的
    指标去决定「要不要继续投钱」。
    """
    n = 6
    groups = _make(
        bpb=[10.0 - i for i in range(n)],            # 递减
        primary=[float(i) for i in range(n)],        # 递增 → ρ = -1（不一致 → 主张成立）
        secondary=[5.0 - i for i in range(n)],       # 递减 → ρ = +1（一致 → 主张已死）
    )
    text = _text(groups)

    assert "核心发现成立" in text, (
        "单轴与交叉冲突时，裁决没有跟着交叉组走：\n" + text
    )
    assert "核心主张不成立" not in text
    assert "主轴" in text and "副轴" in text, "应把主轴与副轴分开说明"


def test_reverse_conflict_also_follows_crossed():
    """反向的冲突也要跟着交叉组 —— 否则上一条可能只是碰巧。"""
    n = 6
    groups = _make(
        bpb=[10.0 - i for i in range(n)],
        primary=[5.0 - i for i in range(n)],         # ρ = +1（一致 → 主张已死）
        secondary=[float(i) for i in range(n)],      # ρ = -1（不一致 → 主张成立）
    )
    text = _text(groups)
    assert "核心主张不成立" in text, "冲突时没有跟着交叉组走：\n" + text
    assert "核心发现成立" not in text


def test_mixed_primary_is_reported_as_insufficient():
    """两个主轴互相矛盾时不许硬下结论。"""
    n = 6
    groups: dict[str, list[dict]] = {}
    for i in range(n):
        gaps = {
            "rare_free_minus_common_free": float(i),        # ρ = -1
            "rare_bound_minus_common_bound": 5.0 - i,       # ρ = +1
        }
        gaps.update({k: 0.0 for k in SECONDARY})
        groups[f"tok-{i}"] = [{"val_bpb": 10.0 - i, "probe_gaps": dict(gaps)}]
    text = _text(groups)
    assert "证据不足" in text
    assert "核心主张不成立" not in text
    assert "核心发现成立" not in text


def test_missing_primary_gaps_give_no_verdict():
    """没有交叉组就**没有裁决** —— 而且要说清去哪里找原因。

    这正是修这个文件之前的状态：跑出来的 `probe_gaps` 有 5 个键，
    而判决只看 3 个单轴键，交叉组被白白浪费。
    """
    groups = _make([1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4])
    for rows in groups.values():
        for r in rows:
            for k in PRIMARY:
                r["probe_gaps"].pop(k, None)
    text = _text(groups)
    assert "没有有效裁决" in text
    assert "rare_free_minus_common_free" in text, "应指出该去哪个键找原因"


def test_none_values_do_not_crash():
    """`probe_gaps` 里出现 None 时不能抛 TypeError（旧代码会）。"""
    groups = _make([1.0, 2.0, 3.0], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
    for rows in groups.values():
        for r in rows:
            r["probe_gaps"]["rare_minus_common"] = None
    text = _text(groups)  # 不应抛异常
    assert "Pilot 判决" in text


def test_summary_always_present():
    """无论走哪个分支，都必须有「汇总裁决」一节 —— 人不该自己去解读表格。"""
    cases = [
        _make([1.0, 2.0, 3.0, 4.0], [0.4, 0.3, 0.2, 0.1], [0.4, 0.3, 0.2, 0.1]),
        _make([1.0, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4]),
    ]
    for g in cases:
        assert "汇总裁决" in _text(g)
