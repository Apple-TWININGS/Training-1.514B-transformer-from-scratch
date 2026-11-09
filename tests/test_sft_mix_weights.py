# -*- coding: utf-8 -*-
"""SFT 采样权重（`--mix`）的单元测试。

为什么要有它：代码版的「×3」原来是靠**复制行**实现的（391,821 行里 32,890 行
是完全重复的对）。改成权重后，份额的正确性全压在这两个纯函数上 ——
错一点点不会报错，只会让训练悄悄吃到错的配比，属于最难查的一类。

跑法：`python -m pytest tests/test_sft_mix_weights.py -q`
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _load():
    p = REPO / "ops" / "train" / "_sft_from_ckpt_051.py"
    spec = importlib.util.spec_from_file_location("_sft051", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def mod():
    return _load()


def test_parse_empty(mod):
    assert mod._parse_mix("") == {}
    assert mod._parse_mix("   ") == {}


def test_row_weight_priority(mod):
    mix = mod._parse_mix('{"code": 5.0, "code*": 3.0, "cot_math": 1.5, "default": 1.0}')
    # 精确名优先于前缀
    assert mod.row_weight("code", mix) == 5.0
    # 前缀命中
    assert mod.row_weight("code_impl", mix) == 3.0
    assert mod.row_weight("code_ml", mix) == 3.0
    # 精确名
    assert mod.row_weight("cot_math", mix) == 1.5
    # 兜底
    assert mod.row_weight("law_qa", mix) == 1.0
    # 空前缀/空 tag 不会崩
    assert mod.row_weight("", mix) == 1.0


def test_row_weight_longest_prefix(mod):
    mix = mod._parse_mix('{"co*": 2.0, "code_*": 7.0, "default": 1.0}')
    assert mod.row_weight("code_impl", mix) == 7.0     # 最长前缀赢
    assert mod.row_weight("cot_math", mix) == 2.0
    assert mod.row_weight("law_qa", mix) == 1.0


def test_row_weight_no_mix_is_identity(mod):
    for tag in ("code", "law_qa", ""):
        assert mod.row_weight(tag, {}) == 1.0


def test_negative_weight_is_clamped(mod):
    mix = mod._parse_mix('{"code*": -3, "default": 1.0}')
    assert mod.row_weight("code", mix) == 0.0


def test_sampling_share_matches_weights(mod):
    """权重 3:1 时，采样占比应当 ≈ 75% / 25%（±3%）。"""
    torch = pytest.importorskip("torch")
    w = torch.tensor([mod.row_weight("code_impl", {"code*": 3.0, "default": 1.0}),
                      mod.row_weight("law_qa", {"code*": 3.0, "default": 1.0})],
                     dtype=torch.float64)
    probs = w / w.sum()
    g = torch.Generator().manual_seed(0)
    idx = torch.multinomial(probs, 20000, replacement=True, generator=g)
    share = float((idx == 0).float().mean())
    assert abs(share - 0.75) < 0.03, share
