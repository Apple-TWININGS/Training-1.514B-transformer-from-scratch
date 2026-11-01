"""stage-0 玩具管线的三处守卫：warmup+cosine、空生成、封条不被覆盖。

为什么合在一个文件里：这三件事都是「根目录 ``train.py`` / ``models/gpt.py`` 那条
**教学管线**」的问题，与 ``research/`` 那条正式训练路径无关 —— 混进
``tests/test_checkpoint.py``（守的是 research 侧 checkpoint）会看不出边界。
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import pytest  # noqa: E402
import torch  # noqa: E402

from models.gpt import GPT, GPTConfig  # noqa: E402
from train import STAGE0_SEAL, lr_at, write_report  # noqa: E402

BASE_LR, WARMUP, TOTAL, MIN_RATIO = 3e-3, 200, 2000, 0.1


def test_warmup_rises_linearly_then_cosine_decays():
    """warmup 段必须**单调爬升**到峰值，之后**单调下降**到下限附近。"""
    lrs = [lr_at(i, BASE_LR, WARMUP, TOTAL, MIN_RATIO) for i in range(TOTAL)]
    rise, fall = lrs[:WARMUP], lrs[WARMUP:]
    assert all(b > a for a, b in zip(rise, rise[1:])), "warmup 段不是单调上升"
    assert all(b <= a + 1e-12 for a, b in zip(fall, fall[1:])), "cosine 段不是单调下降"
    assert max(lrs) == pytest.approx(BASE_LR, rel=1e-12), "峰值不等于 base_lr"
    assert lrs[0] == pytest.approx(BASE_LR / WARMUP), "第一步不是 base_lr/warmup"
    # 峰值必须出现在 warmup 的**末尾**，不是开头 —— 反了就是「先余弦再 warmup」
    assert lrs.index(max(lrs)) >= WARMUP - 1
    assert lrs[-1] == pytest.approx(BASE_LR * MIN_RATIO, rel=1e-3)
    assert all(0 < v <= BASE_LR for v in lrs)


def test_schedule_degrades_gracefully():
    """``warmup=0`` 正常，``warmup >= total`` 是纯线性爬坡（不会到峰值）。"""
    assert lr_at(0, BASE_LR, 0, TOTAL, MIN_RATIO) == pytest.approx(BASE_LR)
    assert lr_at(TOTAL - 1, BASE_LR, 0, TOTAL, MIN_RATIO) == pytest.approx(
        BASE_LR * MIN_RATIO, rel=1e-3)
    # ⚠️ warmup 比总步数还长时，全程都在 warmup 分支里 ⇒ 学习率只爬到 100/500 = 20%。
    #    这个语义与 research.runner.lr_at 一致（上面那条对跑测试会守住），但它是个
    #    沉默的误配置，train.py 会在启动时把它打印出来。
    assert lr_at(99, BASE_LR, 500, 100, MIN_RATIO) == pytest.approx(
        BASE_LR * 100 / 500, rel=1e-3)
    assert lr_at(3, BASE_LR, 4, 4, 0.0) == pytest.approx(BASE_LR)


def test_matches_research_runner_schedule():
    """与 ``research.runner.lr_at`` 逐点相同。

    ⚠️ 这是**两份实现**（教学管线不该背 research 侧的 Rust 分词器栈与探针装置），
    所以必须有东西把它们钉住：``tests/test_pilot_analysis.py`` 已经因为「另写一份
    调度会与训练实现分叉」栽过一次。这里用密集网格对跑，任何一边改了都会红。
    """
    from research.runner import lr_at as runner_lr_at

    for warmup in (0, 1, 200, 1000):
        for total in (100, 2000):
            for step in range(0, max(total, warmup) + 1, 7):
                assert lr_at(step, BASE_LR, warmup, total, MIN_RATIO) == pytest.approx(
                    runner_lr_at(step, BASE_LR, warmup, total, MIN_RATIO), rel=1e-12)


def test_generate_with_zero_new_tokens_returns_empty():
    """``max_new_tokens=0`` 返回 (B, 0)，而不是让 ``torch.cat([])`` 抛异常。"""
    model = GPT(GPTConfig(vocab_size=32, n_layer=1, n_head=2, n_embd=16, block_size=16))
    x = torch.randint(0, 32, (2, 4))
    for cache in (True, False):
        out = model.generate(x, max_new_tokens=0, use_kv_cache=cache)
        assert out.shape == (2, 0), f"use_kv_cache={cache} 时形状是 {tuple(out.shape)}"
        assert out.dtype == torch.long
    one = model.generate(x, max_new_tokens=1, use_kv_cache=True)
    assert one.shape == (2, 1), "正常的 1 步生成被 0 的分支带坏了"


def _tiny_result() -> dict:
    """``write_report`` 需要的最小 result（不跑训练）。"""
    cfg = GPTConfig(vocab_size=1899, n_layer=4, n_head=4, n_embd=128, block_size=128)
    return {"cfg": cfg, "vocab": 1899, "steps": 500, "ppl": 122.2,
            "final": {"train": 4.1, "val": 4.8},
            "history": {"train": [(500, 4.1)], "val": [(500, 4.8)], "lr": [(500, 3e-4)]},
            "samples": [("清华", "大学的")], "lr": BASE_LR, "warmup_steps": WARMUP,
            "min_lr_ratio": MIN_RATIO}


def test_report_writes_in_place_when_there_is_no_seal(tmp_path):
    out = tmp_path / "训练报告.md"
    write_report(_tiny_result(), out)
    text = out.read_text(encoding="utf-8")
    assert "字符级 GPT 训练报告" in text and "训练损失" in text
    assert not (tmp_path / "训练报告-重跑.md").exists()


def test_report_refuses_to_overwrite_the_sealed_stage0_report(tmp_path):
    """带 stage-0 封条的报告是冻结的历史证据，重跑不许把它冲掉。

    没有这条守卫时，``write_report`` 会从头重写整个文件 —— 封条、以及「这些数字
    无法从现存权重复现」的声明会一起消失，而「为什么 PPL 122 不能引用」就没有出处了。
    """
    out = tmp_path / "训练报告.md"
    sealed = f"> # 🧊 {STAGE0_SEAL} —— 冻结于 2026-08-22\n>\n> 原文数字：PPL 122.2\n"
    out.write_text(sealed, encoding="utf-8")
    write_report(_tiny_result(), out)
    assert out.read_text(encoding="utf-8") == sealed, "封条报告被覆盖了"
    rerun = tmp_path / "训练报告-重跑.md"
    assert rerun.is_file(), "重跑结果没有落盘到 -重跑 文件里"
    assert "字符级 GPT 训练报告" in rerun.read_text(encoding="utf-8")
