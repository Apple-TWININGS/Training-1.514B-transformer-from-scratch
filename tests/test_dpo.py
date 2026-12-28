# -*- coding: utf-8 -*-
"""DPO 训练器轻量单测（CPU；微型 GPT500 + 假 tokenizer；不依赖真实 tokenizer/ckpt）。

覆盖：loss 符号/数值/梯度方向、prompt mask、chosen/rejected 的 EOS、tokenization 与
truncation、collate padding、logp 求和与手算一致、参考缓存指纹、pair 采样器、学习率
日程，以及一个微型端到端 DPO 更新（loss 从 ln2 下降、margin 变正）。
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import sys

import pytest
import torch

PROJECT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from ops.train import _dpo  # noqa: E402
from research.pretrain500 import GPT500  # noqa: E402

EOS = 1


class _Enc:
    def __init__(self, ids):
        self.ids = ids


class _Tok:
    """每字符 → 2..61 的 id（不含 EOS）；空串 → []。"""

    def encode(self, s):
        return _Enc([2 + (ord(ch) % 60) for ch in s])


def _tiny():
    torch.manual_seed(0)
    return GPT500(vocab=64, d=32, n_layer=2, n_head=2, n_kv=1, hidden=64,
                  max_seq=128, modern=True, tie=True)


# --------------------------------------------------------------------------- #
# DPO loss
# --------------------------------------------------------------------------- #
def test_dpo_loss_numeric_and_sign():
    beta = 0.1
    pc, pr = torch.tensor([-10.0]), torch.tensor([-20.0])
    rc, rr = torch.tensor([-15.0]), torch.tensor([-15.0])
    loss, margin, acc = _dpo.dpo_loss(pc, pr, rc, rr, beta)
    # margin = beta * ((pc - pr) - (rc - rr)) = 0.1 * (10 - 0) = 1
    assert margin.item() == pytest.approx(1.0)
    # -logsigmoid(1) = log(1 + e^{-1}) = softplus(-1) ≈ 0.31326
    assert loss.item() == pytest.approx(math.log(1.0 + math.exp(-1.0)), abs=1e-6)
    assert acc.item() == 1.0

    # chosen 比 rejected 差 → margin<0、loss 更大
    loss_bad, margin_bad, acc_bad = _dpo.dpo_loss(pr, pc, rc, rr, beta)
    assert margin_bad.item() == pytest.approx(-1.0)
    assert loss_bad.item() == pytest.approx(math.log(1.0 + math.exp(1.0)), abs=1e-6)
    assert loss_bad.item() > loss.item()
    assert acc_bad.item() == 0.0

    # policy == ref → margin 0 → loss = ln2
    loss_eq, margin_eq, _ = _dpo.dpo_loss(rc, rr, rc, rr, beta)
    assert margin_eq.item() == pytest.approx(0.0)
    assert loss_eq.item() == pytest.approx(math.log(2.0), abs=1e-6)


def test_dpo_loss_batch_matches_manual():
    beta = 0.1
    pc = torch.tensor([-5.0, -8.0])
    pr = torch.tensor([-9.0, -7.0])
    rc = torch.tensor([-6.0, -8.0])
    rr = torch.tensor([-8.0, -8.0])
    loss, margin, acc = _dpo.dpo_loss(pc, pr, rc, rr, beta)
    m = beta * ((pc - pr) - (rc - rr))
    expected = (-torch.nn.functional.logsigmoid(m)).mean()
    assert torch.allclose(loss, expected)
    assert torch.allclose(margin, torch.tensor([0.2, -0.1]))
    assert acc.item() == pytest.approx(0.5)
    # beta 越大 margin 越大（loss 对偏好方向的灵敏度）
    _, margin_big, _ = _dpo.dpo_loss(pc, pr, rc, rr, 1.0)
    assert torch.allclose(margin_big, 10.0 * margin)


def test_dpo_loss_gradient_direction():
    beta = 0.1
    pc = torch.tensor([-10.0], requires_grad=True)
    pr = torch.tensor([-20.0], requires_grad=True)
    loss, margin, _ = _dpo.dpo_loss(pc, pr, torch.tensor([-15.0]), torch.tensor([-15.0]), beta)
    loss.backward()
    # 提高 chosen 的 logp 应降低 loss；提高 rejected 的 logp 应升高 loss
    assert pc.grad.item() < 0
    assert pr.grad.item() > 0
    # d loss / d pc = -beta * sigmoid(-margin)，margin=1
    expected = -beta * torch.sigmoid(torch.tensor(-1.0)).item()
    assert pc.grad.item() == pytest.approx(expected, abs=1e-7)
    assert pr.grad.item() == pytest.approx(-expected, abs=1e-7)


# --------------------------------------------------------------------------- #
# tokenization / truncation / prompt mask
# --------------------------------------------------------------------------- #
def test_encode_pair_adds_eos_and_masks_prompt():
    tok = _Tok()
    e = _dpo.encode_pair(tok, "AB", "cd", "ef", max_len=64)
    p = tok.encode("AB").ids
    c = tok.encode("cd").ids
    r = tok.encode("ef").ids
    assert e["prompt_ids"] == p
    assert e["chosen_ids"] == p + c + [EOS]
    assert e["rejected_ids"] == p + r + [EOS]
    assert e["chosen_labels"] == [-100] * len(p) + c + [EOS]
    assert e["rejected_labels"] == [-100] * len(p) + r + [EOS]
    for key in ("chosen", "rejected"):
        ids, lab = e[f"{key}_ids"], e[f"{key}_labels"]
        assert len(ids) == len(lab)
        assert ids[-1] == EOS and lab[-1] == EOS
        assert all(x == -100 for x in lab[:len(p)])          # prompt 段被遮
        assert all(x != -100 for x in lab[len(p):])          # 答案段（含 EOS）算 loss
        assert ids[:len(p)] == p                             # 两条序列共用 prompt
    # chosen / rejected 的答案段互不相同
    assert e["chosen_ids"][len(p):] != e["rejected_ids"][len(p):]


def test_encode_pair_empty_answer_still_gets_eos():
    tok = _Tok()
    e = _dpo.encode_pair(tok, "AB", "", "", max_len=64)
    p = tok.encode("AB").ids
    assert e["chosen_ids"] == p + [EOS]
    assert e["chosen_labels"] == [-100] * len(p) + [EOS]
    assert e["rejected_ids"] == p + [EOS]


def test_encode_pair_short_pair_not_truncated():
    tok = _Tok()
    e = _dpo.encode_pair(tok, "AB", "c", "de", max_len=64)
    p, c, r = tok.encode("AB").ids, tok.encode("c").ids, tok.encode("de").ids
    assert e["prompt_ids"] == p
    assert e["chosen_ids"] == p + c + [EOS]
    assert e["rejected_ids"] == p + r + [EOS]


def test_encode_pair_truncation_keeps_eos_and_prompt_tail():
    tok = _Tok()
    prompt, chosen, rejected = "P" * 40, "C" * 30, "R" * 5
    max_len = 16
    e = _dpo.encode_pair(tok, prompt, chosen, rejected, max_len=max_len)
    assert len(e["chosen_ids"]) == max_len           # 长答案那一侧撑满上限
    assert len(e["rejected_ids"]) <= max_len
    assert 1 <= len(e["prompt_ids"])                 # 至少留 1 个 prompt token
    # prompt 从左侧截断：保留原 prompt 的尾部
    assert e["prompt_ids"] == tok.encode(prompt).ids[-len(e["prompt_ids"]):]
    for key in ("chosen", "rejected"):
        ids, lab = e[f"{key}_ids"], e[f"{key}_labels"]
        assert len(ids) == len(lab) <= max_len
        assert ids[-1] == EOS and lab[-1] == EOS     # 截断后 EOS 仍在末尾
        assert ids[:len(e["prompt_ids"])] == e["prompt_ids"]
        assert all(x == -100 for x in lab[:len(e["prompt_ids"])])
        assert all(x != -100 for x in lab[len(e["prompt_ids"]):])
    # chosen 答案被截成 15 个 token（14 个内容 token + EOS）
    n_ans = max_len - len(e["prompt_ids"])
    assert sum(1 for x in e["chosen_labels"] if x != -100) == n_ans
    assert e["chosen_ids"][-2] == tok.encode(chosen).ids[n_ans - 2]
    # rejected 短，按 max(chosen, rejected) 的口径共用同一段 prompt
    assert len(e["rejected_ids"]) == len(e["prompt_ids"]) + len(tok.encode(rejected).ids) + 1


def test_encode_pair_rejects_bad_inputs():
    tok = _Tok()
    with pytest.raises(ValueError):
        _dpo.encode_pair(tok, "AB", "c", "d", max_len=3)
    with pytest.raises(ValueError):
        _dpo.encode_pair(tok, "", "c", "d", max_len=16)


# --------------------------------------------------------------------------- #
# collate / logp 求和
# --------------------------------------------------------------------------- #
def test_collate_pads_ids_and_masks_labels():
    ids, lab = _dpo.collate([([2, 3, 4, 1], [-100, -100, 4, 1]), ([2, 1], [-100, 1])], pad_id=0)
    assert ids.shape == (2, 4) and lab.shape == (2, 4)
    assert ids[0].tolist() == [2, 3, 4, 1]
    assert ids[1].tolist() == [2, 1, 0, 0]
    assert lab[0].tolist() == [-100, -100, 4, 1]
    assert lab[1].tolist() == [-100, 1, -100, -100]
    assert (lab != -100).sum(dim=1).tolist() == [2, 1]


def test_sequence_logp_sums_matches_manual_and_ignores_padding():
    tok = _Tok()
    model = _tiny().train()
    e = _dpo.encode_pair(tok, "AB", "cdef", "E", max_len=64)
    seqs = [(e["chosen_ids"], e["chosen_labels"]), (e["rejected_ids"], e["rejected_labels"])]
    assert len(seqs[0][0]) != len(seqs[1][0])        # 两条长度不同 → 会触发 padding
    ids, lab = _dpo.collate(seqs)
    sums = _dpo.sequence_logp_sums(model, ids, lab)
    # 手算：全序列 logits → log_softmax → gather 答案位置 → 求和
    logits = model(ids[:, :-1]).float()
    y = lab[:, 1:]
    manual = []
    for i in range(ids.shape[0]):
        m = y[i] != -100
        lp = torch.log_softmax(logits[i], dim=-1)
        manual.append(lp[m].gather(-1, y[i][m].unsqueeze(-1)).sum())
    manual = torch.stack(manual)
    assert torch.allclose(sums, manual, atol=1e-5)
    # 单独算（无 padding）与 batch 内对应行一致 → padding 不影响结果
    for i, (x, l) in enumerate(seqs):
        single = _dpo.sequence_logp_sums(model, *_dpo.collate([(x, l)]))
        assert torch.allclose(single[0], sums[i], atol=1e-5)


def test_sequence_logp_sums_backward():
    tok = _Tok()
    model = _tiny().train()
    e = _dpo.encode_pair(tok, "AB", "cd", "ef", max_len=64)
    ids, lab = _dpo.collate([(e["chosen_ids"], e["chosen_labels"]),
                             (e["rejected_ids"], e["rejected_labels"])])
    sums = _dpo.sequence_logp_sums(model, ids, lab)
    assert sums.shape == (2,) and torch.isfinite(sums).all()
    sums.sum().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)


# --------------------------------------------------------------------------- #
# 微型端到端：policy=ref 起步，几步后 margin 变正、loss 下降
# --------------------------------------------------------------------------- #
def test_mini_dpo_step_reduces_loss_and_raises_margin():
    tok = _Tok()
    torch.manual_seed(1)
    ref = _tiny().eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    e = _dpo.encode_pair(tok, "Translate: hello world", "你好，世界", "hello", max_len=64)
    ids_c, lab_c = _dpo.collate([(e["chosen_ids"], e["chosen_labels"])])
    ids_r, lab_r = _dpo.collate([(e["rejected_ids"], e["rejected_labels"])])
    with torch.no_grad():
        ref_c = _dpo.sequence_logp_sums(ref, ids_c, lab_c)
        ref_r = _dpo.sequence_logp_sums(ref, ids_r, lab_r)

    policy = copy.deepcopy(ref).train()
    for p in policy.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(policy.parameters(), lr=0.02, betas=(0.9, 0.95), weight_decay=0.0)
    losses, margins = [], []
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        pc = _dpo.sequence_logp_sums(policy, ids_c, lab_c)
        pr = _dpo.sequence_logp_sums(policy, ids_r, lab_r)
        loss, margin, acc = _dpo.dpo_loss(pc, pr, ref_c, ref_r, 0.1)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        margins.append(margin.item())
    assert losses[0] == pytest.approx(math.log(2.0), abs=1e-5)   # 起步 policy==ref
    assert margins[0] == pytest.approx(0.0, abs=1e-5)
    assert losses[-1] < losses[0] - 0.01
    assert margins[-1] > 0
    assert all(math.isfinite(x) for x in losses)
    # ref 一直冻结
    assert all(p.grad is None for p in ref.parameters())


# --------------------------------------------------------------------------- #
# 数据读取 / 指纹 / 采样器 / lr 日程
# --------------------------------------------------------------------------- #
def test_load_pairs_skips_bad_rows(tmp_path):
    p = tmp_path / "pairs.jsonl"
    lines = [
        json.dumps({"prompt": "q1", "chosen": "c1", "rejected": "r1", "tag": "x"}),
        json.dumps({"prompt": "q2", "chosen": "c2"}),                    # 缺 rejected
        json.dumps({"prompt": "  ", "chosen": "c", "rejected": "r"}),    # 空 prompt
        "{not json",
        "[]",
        json.dumps({"prompt": "q4", "chosen": "c4", "rejected": "r4"}),
        "",
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = _dpo.load_pairs(str(p))
    assert [r["prompt"] for r in rows] == ["q1", "q4"]
    assert all(set(r) == {"prompt", "chosen", "rejected"} for r in rows)


def test_pairs_fingerprint_tracks_config(tmp_path):
    init = tmp_path / "init.pt"
    init.write_bytes(b"fake-weights" * 8)
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text('{"prompt":"p","chosen":"c","rejected":"r"}\n', encoding="utf-8")
    tokf = tmp_path / "tok.json"
    tokf.write_text("{}", encoding="utf-8")
    fp = _dpo.pairs_fingerprint(str(init), str(pairs), str(tokf), 512)
    assert fp == _dpo.pairs_fingerprint(str(init), str(pairs), str(tokf), 512)
    assert fp != _dpo.pairs_fingerprint(str(init), str(pairs), str(tokf), 256)   # max_len 变了
    # pairs 内容变了 → 指纹变
    pairs.write_text('{"prompt":"p2","chosen":"c","rejected":"r"}\n', encoding="utf-8")
    assert fp != _dpo.pairs_fingerprint(str(init), str(pairs), str(tokf), 512)
    # init 被替换（size 变了）→ 指纹变
    init.write_bytes(b"other-weights" * 9)
    assert fp != _dpo.pairs_fingerprint(str(init), str(pairs), str(tokf), 512)


def test_pair_sampler_deterministic_and_covers_epoch():
    s1, s2 = _dpo.PairSampler(5, seed=7), _dpo.PairSampler(5, seed=7)
    a = [s1.next() for _ in range(5)]
    b = [s2.next() for _ in range(5)]
    assert sorted(a) == [0, 1, 2, 3, 4]          # 一个 epoch 覆盖全部 pair
    assert a == b                                 # 同 seed 可复现
    assert sorted(s1.next() for _ in range(5)) == [0, 1, 2, 3, 4]  # 下一轮重新覆盖
    assert len(s1.take(3)) == 3                                   # take 批量取用


def test_lr_schedule_warmup_cosine():
    assert _dpo.lr_at(1, 100, 1e-6, 10) == pytest.approx(1e-7)
    assert _dpo.lr_at(10, 100, 1e-6, 10) == pytest.approx(1e-6)
    assert _dpo.lr_at(100, 100, 1e-6, 10, 0.1) == pytest.approx(1e-7)
    assert _dpo.lr_at(55, 100, 1e-6, 10, 0.0) == pytest.approx(5e-7)
    # warmup 之后单调不增；warmup 内单调不减
    warm = [_dpo.lr_at(s, 100, 1e-6, 10) for s in range(1, 11)]
    assert all(warm[i] <= warm[i + 1] for i in range(len(warm) - 1))
    decay = [_dpo.lr_at(s, 100, 1e-6, 10) for s in range(11, 101)]
    assert all(decay[i] >= decay[i + 1] for i in range(len(decay) - 1))
    # warmup=0 时直接 cosine
    assert _dpo.lr_at(1, 2, 1e-6, 0, 0.1) > _dpo.lr_at(2, 2, 1e-6, 0, 0.1)
