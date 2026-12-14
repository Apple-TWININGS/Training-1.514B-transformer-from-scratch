# -*- coding: utf-8 -*-
"""GRPO 机制 + 规则奖励的轻量单测（CPU，微型 GPT500；不依赖真实 tokenizer/ckpt）。"""
from __future__ import annotations

import sys
import pathlib

import pytest
import torch

PROJECT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from ops.train import _grpo, _rl_reward  # noqa: E402
from research.pretrain500 import GPT500  # noqa: E402


class _Enc:
    def __init__(self, ids):
        self.ids = ids


class _Tok:
    def encode(self, s):
        return _Enc([2 + (ord(ch) % 60) for ch in s])

    def decode(self, ids):
        return "".join(chr(ord("a") + int(i) % 26) for i in ids)


def _tiny():
    torch.manual_seed(0)
    return GPT500(vocab=64, d=32, n_layer=2, n_head=2, n_kv=1, hidden=64,
                  max_seq=64, modern=True, tie=True)


def test_sample_group_shapes_and_text():
    model = _tiny().eval()
    tok = _Tok()
    res = _grpo.sample_group(model, tok, "hi", group=2, max_new=4,
                             temp=1.0, top_p=1.0, device="cpu")
    assert len(res) == 2
    for text, ids in res:
        assert isinstance(text, str)
        assert 0 < len(ids) <= 4


def test_batch_logp_and_grpo_loss_backward():
    model = _tiny().train()
    prompt = [2, 3, 4]
    gens = [[5, 6], [7]]
    logp, sid = _grpo.batch_logp(model, prompt, gens, "cpu")
    assert logp.numel() == 3
    assert sorted(sid.tolist()) == [0, 0, 1]
    adv = torch.tensor([1.0, -0.5], device=logp.device)[sid]
    loss = _grpo.grpo_loss(logp, logp.detach(), logp.detach(), adv, sid, 0.2, 0.001)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)


def test_reward_numeric_and_exact():
    num = {"tag": "arith_drill", "a": "所以答案是：24.48 吨"}
    assert _rl_reward.score_answer(num, "约 24.48 吨")["ok"]
    assert not _rl_reward.score_answer(num, "约 24.5 吨")["ok"]
    ex = {"tag": "logic_bool", "a": "答案：不能"}
    assert _rl_reward.score_answer(ex, "答案：不能")["ok"]
    assert not _rl_reward.score_answer(ex, "答案：能")["ok"]
    order = {"tag": "logic_order", "a": "答案：丙＞壬＞乙＞己"}
    assert _rl_reward.score_answer(order, "从高到低是丙、壬、乙、己")["ok"]


def test_reward_format_penalizes_empty():
    it = {"tag": "math_chain", "a": "答案：12 元"}
    sc = _rl_reward.score_answer(it, "", n_tokens=1)
    assert sc["reward"] < 0.2
