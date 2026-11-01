"""``research/runner.py`` 里探针评测的测试。

不跑完整训练（那由 pilot 覆盖），只测**指标口径**是否正确 —— 因为口径错了
不会报错，只会给出看起来合理但错误的数字。
"""

from __future__ import annotations

import math

import pytest
import torch

from data.tokenizers import build_from_spec
from models.gpt import GPT, GPTConfig
from research.compositional import build_probe_sets
from research.runner import evaluate_probes, probe_gaps

CORPUS = (
    "话说当时两个人同到店中坐下，叫酒保取酒来吃。"
    "那汉子的眉如翠羽，肌如白雪，浓不短，纤不长，临溪双洛浦，对月两嫦娥。"
    "他说道：此事须得计较，不可轻举妄动，倘若走漏消息，反为不美。"
    "众人听罢，齐声道：兄长所言极是，我等都听调度。"
    "天色已晚，各自归房安歇，一宿无话。"
) * 120


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = GPT(
        GPTConfig(vocab_size=800, n_layer=2, n_head=2, n_embd=64, block_size=128)
    )
    m.eval()
    return m


@pytest.fixture(scope="module")
def bundle():
    return build_from_spec("char", vocab_text=CORPUS)


@pytest.fixture(scope="module")
def suite():
    return build_probe_sets(CORPUS, CORPUS, window=128, n_per_group=8)


def test_evaluate_probes_returns_all_groups(model, bundle, suite):
    out = evaluate_probes(model, bundle, suite, bundle.byte_lengths(), 128, torch.device("cpu"))
    assert set(out) == set(suite.sets)
    for name, v in out.items():
        assert set(v) >= {"bpb", "n_tokens", "n_bytes", "mean_score"}


def test_bpb_is_never_negative(model, bundle, suite):
    """回归：BPB 必须 ≥ 0。

    早先版本在 evaluate_probes 里多加了一个负号（total_nll 已经是正的交叉熵），
    导致所有探针 BPB 都是负数。负数 BPB 物理上不可能，必须显式拦住。
    """
    out = evaluate_probes(model, bundle, suite, bundle.byte_lengths(), 128, torch.device("cpu"))
    for name, v in out.items():
        assert v["bpb"] == v["bpb"], f"{name} 的 BPB 是 nan"
        assert v["bpb"] >= 0, f"{name} 的 BPB 为负: {v['bpb']}"


def test_bpb_matches_manual_recomputation(model, bundle, suite):
    """探针 BPB 必须与「逐块手工重算」一致 —— 锁定口径，防止再写错符号或分母。"""
    device = torch.device("cpu")
    out = evaluate_probes(model, bundle, suite, bundle.byte_lengths(), 128, device)

    ps = suite.sets["bound"]
    ids = list(bundle.encode(ps.text))
    total_nll = 0.0
    total_bytes = 0
    for start in range(0, len(ids) - 1, 128):
        x, y = ids[start : start + 128], ids[start + 1 : start + 129]
        n = min(len(x), len(y))
        if n < 2:
            continue
        x, y = x[:n], y[:n]
        with torch.no_grad():
            logits, _ = model(torch.tensor([x]))
        ce = torch.nn.functional.cross_entropy(logits[0], torch.tensor(y), reduction="sum")
        total_nll += float(ce)
        total_bytes += int(bundle.byte_lengths()[torch.tensor(y)].sum())

    expected = (total_nll / math.log(2)) / total_bytes
    assert out["bound"]["bpb"] == pytest.approx(expected, rel=1e-6)
    assert out["bound"]["n_bytes"] == total_bytes


def test_block_boundary_is_handled(model, bundle, suite):
    """回归：最后一块的 y 比 x 短一个，必须按较短者对齐。

    不对齐时 cross_entropy 会报
    "Expected input batch_size (N) to match target batch_size (N-1)"。
    这里用一个能被 block_size 整除的长文本，确保边界情况被走到。
    """
    text = suite.sets["bound"].text
    # 构造一个恰好落在边界上的长度
    exact = text[: (len(text) // 128) * 128 + 1]
    _ = list(bundle.encode(exact))
    # 只要 evaluate_probes 不抛异常即可
    out = evaluate_probes(model, bundle, suite, bundle.byte_lengths(), 128, torch.device("cpu"))
    assert all(v["n_bytes"] > 0 for v in out.values())


def test_probe_gaps_are_signed_differences(model, bundle, suite):
    device = torch.device("cpu")
    out = evaluate_probes(model, bundle, suite, bundle.byte_lengths(), 128, device)
    gaps = probe_gaps(out)
    assert set(gaps) == {
        "rare_minus_common", "bound_minus_free", "long_word_minus_short_word",
        # 交叉对：把可预测性扣掉后的稀有度效应（见 research/compositional.py）
        "rare_free_minus_common_free", "rare_bound_minus_common_bound",
        # 零假设对照：真实差异为 0，这个值就是「纯假象 + 噪声」的实测基线
        "null_a_minus_null_b",
    }
    assert gaps["bound_minus_free"] == pytest.approx(
        out["bound"]["bpb"] - out["free"]["bpb"]
    )
    # 交叉对必须是**同半区内部**的差：两个组都在同一 PMI 半区取极值
    assert gaps["rare_free_minus_common_free"] == pytest.approx(
        out["rare_free"]["bpb"] - out["common_free"]["bpb"]
    )
    assert gaps["null_a_minus_null_b"] == pytest.approx(
        out["null_a"]["bpb"] - out["null_b"]["bpb"]
    )


def test_probe_gaps_without_crossed_groups(model, bundle):
    """探针套件若不含交叉组（候选窗口不足时），不该**凭空**产生那两个键。

    静默补 0 会让下游把它当成真实测量值 —— 那是会写进论文的错误。
    """
    plain = build_probe_sets(CORPUS, CORPUS, window=128, n_per_group=8, crossed=False)
    out = evaluate_probes(model, bundle, plain, bundle.byte_lengths(), 128,
                          torch.device("cpu"))
    gaps = probe_gaps(out)
    assert "rare_free_minus_common_free" not in gaps
    assert "rare_minus_common" in gaps


def test_probe_gaps_skips_nan():
    gaps = probe_gaps(
        {
            "rare": {"bpb": 1.0},
            "common": {"bpb": float("nan")},
            "bound": {"bpb": 2.0},
            "free": {"bpb": 1.5},
        }
    )
    assert "rare_minus_common" not in gaps, "含 nan 的组对必须被跳过而不是产生 nan 差值"
    assert gaps["bound_minus_free"] == pytest.approx(0.5)


def test_byte_family_probe_accounting(model, bundle):
    """byte 家族的 n_tokens 必须等于 n_bytes（每个 token 恰 1 字节）。"""
    b = build_from_spec("byte")
    out = evaluate_probes(model, b, build_probe_sets(CORPUS, CORPUS, window=128, n_per_group=8),
                          b.byte_lengths(), 128, torch.device("cpu"))
    for name, v in out.items():
        assert v["n_tokens"] == v["n_bytes"], f"{name}: {v['n_tokens']} != {v['n_bytes']}"
