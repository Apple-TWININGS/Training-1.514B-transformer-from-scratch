"""判别式知识度量（多项选择）的守卫。

它存在的理由：生成式填空在 110M 模型上四个阶段全是 0.00（尺子在地板上），
所以「知识没涨」只能读作「没测到涨」。判别式度量必须**有分辨力**才对得起结论 ——
而「有分辨力」本身是可测的：命中率要明显高于随机基线 1/(1+K)。

⚠️ 还要钉住一件容易错的事：候选的打分必须**长度归一化**。不归一化的话长候选天然
拿更负的总分，模型会系统性偏好短候选 —— 而干扰项是配过长度的。
"""

from __future__ import annotations

import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.tokenizers import build  # noqa: E402
from research import posttrain as PT  # noqa: E402
from research.posttrain_data import to_multiple_choice  # noqa: E402

ITEMS = [
    {"prompt": "中国的首都是▢。", "answer": "北京"},
    {"prompt": "水的化学式是▢。", "answer": "H2O"},
    {"prompt": "一年有▢个月。", "answer": "十二"},
    {"prompt": "地球绕着▢转。", "answer": "太阳"},
    {"prompt": "光速约为▢万公里每秒。", "answer": "三十"},
]


def test_candidates_contain_the_gold_and_are_shuffled():
    mc = to_multiple_choice(ITEMS, n_distractors=3, seed=0)
    assert len(mc) == len(ITEMS)
    for m in mc:
        assert len(m["candidates"]) == 4
        assert m["candidates"][m["correct_index"]] == m["answer"]
        assert m["candidates"].count(m["answer"]) == 1, "真答案不能重复出现"
    # 打乱过：correct_index 不应恒定在某个位置
    assert len({m["correct_index"] for m in mc}) > 1, "候选没打乱"


def test_multiple_choice_is_deterministic():
    a = to_multiple_choice(ITEMS, seed=7)
    b = to_multiple_choice(ITEMS, seed=7)
    assert [m["candidates"] for m in a] == [m["candidates"] for m in b]


def test_mc_metric_has_resolution_above_chance():
    """**这条测试是这个指标存在的理由**：它必须能给出高于随机的命中率。

    用一个「偏好某个固定 token 序列」的桩模型做不到这件事（它对所有候选给同一个分，
    名次全靠排序稳定性）。所以这里用**真语料上训过的 char 分词器 + 真实模型**太贵；
    改用「给真答案加分、给干扰项减分」的桩，验证打分管道能把信号读出来。
    """
    bundle = build("byte")
    gold_of = {it["prompt"].replace("▢", "____"): it["answer"] for it in ITEMS}

    class _Gold:
        """桩：不真的建模型，直接替换 ``_seq_logp`` —— 这条测试验的是**打分与排序**，
        不是模型。用假 logits 去驱动真模型会让测试又长又脆。"""

        def __call__(self, *a, **kw):        # pragma: no cover - 不该被调用
            raise AssertionError("这条桩只测打分逻辑，不该经过模型前向")

    def fake_logp(model, ids, plen, device, amp="bf16"):
        # ⚠️ 必须按**题干**找该题的真答案，不能全局按文本给分：干扰项本身就是
        #    别的条目的真答案，全局打分会让所有候选都是 1.0（全平局）。
        #    第一版就是这么写的，命中率 0.2 —— 看起来像实现错了，其实是测试错了。
        prompt = bundle.decode(ids[:plen])
        cand = bundle.decode(ids[plen:])
        gold = gold_of.get(prompt)
        if gold is None:
            return torch.tensor(0.0)
        return torch.tensor(1.0 if cand == gold else 0.0)

    orig = PT._seq_logp
    PT._seq_logp = fake_logp
    try:
        r = PT.mc_accuracy(_Gold(), bundle, ITEMS, device="cpu")
    finally:
        PT._seq_logp = orig
    assert r["mc_n"] == len(ITEMS)
    assert r["mc_acc"] == 1.0, "真答案得高分时必须全部命中"
    assert r["mc_rank"] == 1.0


def test_mc_metric_reports_chance_when_the_model_is_indifferent():
    """对候选一视同仁的模型应当落在随机基线附近（这里靠排序稳定，不强制等于 0.25）。"""
    bundle = build("byte")

    def flat_logp(model, ids, plen, device, amp="bf16"):
        return torch.tensor(0.0)

    orig = PT._seq_logp
    PT._seq_logp = flat_logp
    try:
        r = PT.mc_accuracy(object(), bundle, ITEMS, device="cpu")
    finally:
        PT._seq_logp = orig
    assert r["mc_n"] == len(ITEMS)
    assert 0.0 <= r["mc_acc"] <= 1.0
    assert 1.0 <= r["mc_rank"] <= 4.0


def test_length_normalisation_is_applied():
    """长度归一化：给「长候选」与「短候选」相同的**总**对数概率时，短候选应当胜出。

    不归一化的话长候选总分会更负、于是永远输 —— 而干扰项是配过长度的，那等于把
    「长度」这个与知识无关的量塞进了分数。
    """
    bundle = build("byte")
    long_ans = "很长的候选答案文本"
    short_ans = "短"
    items = [{"prompt": f"题{i}▢", "answer": long_ans if i % 2 == 0 else short_ans}
             for i in range(6)]

    def const_total_logp(model, ids, plen, device, amp="bf16"):
        return torch.tensor(-10.0)          # 所有候选的**总** logp 相同

    orig = PT._seq_logp
    PT._seq_logp = const_total_logp
    try:
        r = PT.mc_accuracy(object(), bundle, items, device="cpu", n_distractors=3)
    finally:
        PT._seq_logp = orig
    # 归一化后：短候选每个 token 的均值更高 ⇒ 短答案胜出 ⇒ 真答案恰好是短答案的那些命中
    assert r["mc_acc"] > 0.0, "归一化没生效的话，短答案永远输，命中率为 0"
