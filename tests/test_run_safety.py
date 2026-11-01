"""上机安全网：设备解析 + 失败上报。

这个文件里的两个 bug 都不是推演出来的，是 **pilot-smoke 第一次在真实 A800 上跑**
时当场抓到的。两条都属于同一类：**出错了却不让任何人知道**。

1. ``--device cuda``（不带 ``:0``）直接抛 ValueError。而 runbook 里让人照抄的
   单卡命令写的正是 ``--device cuda`` —— 照着文档抄就会炸。多卡路径用
   ``cuda:$i`` 反而没事，所以这个 bug 藏得住。
2. 两个 run 全挂之后，sweep 打印的是「**[sweep] 完成**，累计耗时 0.0s」，
   而结果文件根本没被创建。一个 8 小时的无人值守任务如果这样收场，
   就是白烧一整晚还以为什么都跑完了。

所以这里的断言盯的不是「功能对不对」，而是**错误有没有被说出来**。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

PROJECT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. 设备解析
# ---------------------------------------------------------------------------
def test_bare_cuda_gets_an_index(monkeypatch):
    """``"cuda"`` 必须被补上序号，否则 set_device 拒绝它。

    实测报错：

        ValueError: Expected a torch.device with a specified index or an integer,
                    but got: cuda

    本地没有 GPU，所以用 monkeypatch 伪造 ``current_device``：
    这条测试验的是**解析逻辑**，不是 CUDA 是否可用。
    """
    import research.runner as R

    assert torch.device("cuda").index is None, (
        "前置条件变了：裸 'cuda' 现在自带序号了？那这条测试的前提不再成立"
    )

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    dev = R._resolve_device("cuda")
    assert dev.type == "cuda"
    assert dev.index == 3, f"裸 'cuda' 应补成当前设备号，实际 {dev}"


def test_explicit_index_is_preserved():
    """带序号的不能被动过 —— 多卡时把 ``cuda:2`` 改到别的卡会毁掉整个分片。"""
    import research.runner as R

    assert R._resolve_device("cuda:2") == torch.device("cuda", 2)
    assert R._resolve_device("cuda:0") == torch.device("cuda", 0)
    assert R._resolve_device("cpu").type == "cpu"


def test_device_accepts_a_device_object():
    import research.runner as R

    assert R._resolve_device(torch.device("cpu")).type == "cpu"


# ---------------------------------------------------------------------------
# 2. 失败必须改变退出码
# ---------------------------------------------------------------------------
def _run_sweep_with(monkeypatch, tmp_path: Path, behaviour):
    """把 run_one 换掉，跑一遍 sweep 的 main()，返回 (SystemExit 或 None, out 路径)。"""
    import research.sweep as S

    monkeypatch.setattr(S, "run_one", behaviour)
    out = tmp_path / "results.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sweep",
            "--sweep", str(PROJECT / "research" / "sweeps" / "pilot-smoke.yaml"),
            "--out", str(out),
        ],
    )
    try:
        S.main()
    except SystemExit as e:
        return e, out
    return None, out


def test_all_runs_failing_is_not_reported_as_completion(monkeypatch, tmp_path, capsys):
    """全部失败 → 非 0 退出，且**不许**出现「完成」。"""
    def boom(*a, **k):
        raise ValueError("Expected a torch.device with a specified index")

    exc, out = _run_sweep_with(monkeypatch, tmp_path, boom)
    cap = capsys.readouterr()
    # ⚠️ 两个不同的地方：
    #   - 已经 print 出去的东西在 cap.out / cap.err；
    #   - `raise SystemExit("…")` 的**消息不会自己打印**，它只在解释器真正退出时
    #     才被输出。被 pytest 捕获后就只存在于异常对象里。
    # 只查其中一处，就会写出「看起来在断言、其实什么都没验」的测试。
    printed = cap.out + cap.err
    msg = str(exc)

    assert exc is not None, "2 个 run 全挂了，却以退出码 0 收场 —— 无人值守会白烧一晚"
    assert exc.code not in (0, None), f"SystemExit 退出了 0：{exc.code!r}"
    assert not out.exists(), "一条结果都没有，却创建了结果文件"
    # 精确匹配那条 bug 的原话。用裸的「完成」会误伤计划行
    # （`计划 2 个 run，已完成 0，本分片待跑 2` 里有「完成」二字）。
    assert "[sweep] 完成" not in printed, (
        f"全军覆没时仍打印了「[sweep] 完成」：\n{printed}"
    )
    assert "都失败" in msg, f"没有明确说清是全军覆没：\n{msg}"


def test_partial_failure_also_exits_nonzero(monkeypatch, tmp_path, capsys):
    """部分失败也要非 0 —— 否则「少跑了几格」会被当成正常收尾。"""
    import research.sweep as S

    calls = {"n": 0}
    real_result = {
        "run_id": "x", "variant": "char", "seed": 0,
        "val_bpb": 1.0, "val_ppl": 2.0, "wall_s": 1.0, "tokens_per_s": 1.0,
        "params": {"non_embedding": 1},
    }

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("第一个 run 挂了")
        return dict(real_result)

    monkeypatch.setattr(S, "run_one", flaky)
    out = tmp_path / "r.jsonl"
    monkeypatch.setattr(
        sys, "argv",
        ["sweep", "--sweep", str(PROJECT / "research" / "sweeps" / "pilot-smoke.yaml"),
         "--out", str(out)],
    )
    with pytest.raises(SystemExit) as ei:
        S.main()
    cap = capsys.readouterr()
    printed = cap.out + cap.err

    assert ei.value.code not in (0, None)
    assert out.exists(), "成功的那一个 run 应该已落盘（重跑才好续上）"
    assert "1/2" in printed, f"应报告部分失败的比例：\n{printed}"
    # 这句在 SystemExit 的消息里，不会出现在已打印的输出中（见上一条测试的说明）
    assert "跳过它们" in str(ei.value), (
        f"应告诉人「重跑会自动续上」，否则他不知道接下来该干什么：\n{ei.value}"
    )
