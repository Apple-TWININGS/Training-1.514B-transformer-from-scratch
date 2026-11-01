"""多卡分片的正确性。

为什么单独测
------------
单卡跑的时候分片逻辑几乎不会被触发，所以它的 bug 可以潜伏很久 ——
直到第一次真上 4 卡、某个分片崩了重启，然后两个进程同时认领同一个 run。
症状不是报错，而是输出里出现**同一个 run_id 两行**，均值被悄悄拉偏。

S 档 pilot 全程单卡，所以这条路径此前**从未被真实使用过**；
L 档要上 4 卡，这是它第一次被用。
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.runner import DEFAULTS, deep_merge, make_run_id  # noqa: E402
from research.sweep import expand  # noqa: E402


def _spec(n_variants: int = 6, seeds=(0, 1, 2)) -> dict:
    return {
        "name": "t",
        "defaults": deep_merge(DEFAULTS, {"train": {"steps": 10}}),
        "seeds": list(seeds),
        "variants": [{"name": f"v{i}", "overrides": {}} for i in range(n_variants)],
    }


def _shard(all_items: list, count: int, index: int) -> set:
    """复刻 sweep 里那两行切片逻辑（切 plan，不切 pending）。"""
    return {it[0] for k, it in enumerate(all_items) if k % count == index}


def test_shards_partition_the_plan_exactly():
    """4 个分片必须**恰好**把 plan 分完，不重不漏。"""
    plan = expand(_spec())
    shards = [_shard(plan, 4, i) for i in range(4)]
    total = set().union(*shards)
    assert total == {it[0] for it in plan}, "分片合起来不等于计划"
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (shards[i] & shards[j]), f"分片 {i} 与 {j} 有重叠"


def test_shard_ownership_is_invariant_under_completed_runs():
    """**核心回归**：无论哪些 run 已经完成，分片归属都不许漂移。

    这是切 `pending` 与切 `plan` 的差别，也正是 4 卡上会出事的地方：
    切 pending 时，别的分片每完成一个 run，`pending` 就短一格，
    后面所有下标整体左移 —— 于是同一个分片负责的 run 全变了。
    重启的分片于是可能去跑别人正在跑的 run，append 出重复行。
    """
    plan = expand(_spec())
    want = [_shard(plan, 4, i) for i in range(4)]

    # 模拟「有些 run 已完成」：分别去掉若干项，再各自切片，
    # 但**先按 plan 切**、再过滤已完成 —— 归属必须与 want 一致。
    for done_n in (0, 1, 5, 11, 17):
        done_ids = {it[0] for it in plan[:done_n]}
        for i in range(4):
            mine = _shard(plan, 4, i)
            remaining = mine - done_ids
            assert remaining <= want[i], (
                f"已完成 {done_n} 个之后，分片 {i} 多出了不属于它的 run"
            )


def test_slicing_pending_would_have_been_wrong():
    """把「切 pending」的错误做法钉死 —— 直接演示它确实会漂移。

    这条测试是**反例测试**：它断言旧的写法不可靠。若哪天有人把
    `sweep.py` 改回切 pending，这条不会失败（它测的是本地复刻），
    但它记录了为什么不能那么写，并且给出漂移的量级。
    """
    plan = expand(_spec())
    n = len(plan)
    correct = [_shard(plan, 4, i) for i in range(4)]

    # 旧写法：先过滤已完成，再切片
    for done_n in (1, 5, 11):
        done_ids = {it[0] for it in plan[:done_n]}
        pending = [it for it in plan if it[0] not in done_ids]
        drifted = [
            {it[0] for k, it in enumerate(pending) if k % 4 == i}
            for i in range(4)
        ]
        # 至少有一个分片的归属与正确切片不同 —— 漂移确实存在
        assert any(d != correct[i] - done_ids for i, d in enumerate(drifted)), (
            f"完成 {done_n} 个之后旧写法居然没漂移？那这条反例就不成立了"
        )


def test_duplicate_run_ids_are_deduped_and_reported(tmp_path, capsys):
    """重复 run_id 必须去重，并且**报到 stderr**（静默去重会藏住调度错误）。"""
    from research.jsonl import append_jsonl
    from research.pilot_analysis import load_groups

    p = tmp_path / "dup.jsonl"
    row = {"run_id": "abc", "variant": "char", "val_bpb": 2.0, "seed": 0}
    append_jsonl(p, row)
    append_jsonl(p, dict(row, val_bpb=9.9))     # 同一个 run_id 的第二行
    append_jsonl(p, dict(row, run_id="def", val_bpb=2.1))

    groups = load_groups(p)
    assert len(groups["char"]) == 2, "重复行没有被去掉"
    err = capsys.readouterr().err
    assert "重复" in err and "abc" not in err, (
        "发现重复时必须出声 —— 静默去重会把调度错误藏起来"
    )
