"""换手量分解工具的回归：三类配对的分法、去重、参差覆盖、混合来源必须炸。

这些守的都是「不报错但结论错」的类型：配对分错类会让「种内底色」与
「跨变体信号」互换；参差覆盖会让中位数悄悄换样本；而把两个不同来源的向量
混在一起，会产出看起来完全正常的一张表。

全部用合成向量，不碰 GPU、不依赖任何 checkpoint。
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import pytest  # noqa: E402

from research import churn_vectors as CV  # noqa: E402


def _vec(variant: str, seed: int, hits: list[int], *, items_sha: str = "same",
         amp: str = "bf16") -> dict:
    """造一份最小向量（hits/ranks 都短，判据只看向量本身）。"""
    ranks = [1 if h else 3 for h in hits]
    return {"variant": variant, "seed": seed, "amp": amp, "checkpoint": f"/tmp/{variant}.pt",
            "hits": hits, "ranks": ranks,
            "file": f"{variant}-s{seed}.json", "items_sha": items_sha,
            "subsets": {k: {"hits": hits, "ranks": ranks} for k in ("all", "cloze", "code")}}


def test_stage_name_carries_the_seed():
    """stage 名必须带 seed —— 换手量那轮用 `L_char`（不带）正是「拆不开」的根源。"""
    assert CV.stage_name("bpe-4000", 3) == "L_bpe4000_s3"
    assert CV.stage_name("char", 0) == "L_char_s0"


def test_three_pair_classes_are_split_correctly():
    """2 变体 × 2 seed = 4 档 → 6 对，三类各 2 对。分错类就换错了样本。"""
    vec = {
        "A0": _vec("A", 0, [1, 1, 0, 0]),
        "A1": _vec("A", 1, [1, 0, 1, 0]),
        "B0": _vec("B", 0, [0, 1, 1, 0]),
        "B1": _vec("B", 1, [0, 0, 1, 1]),
    }
    g = CV.classify_pairs(vec)
    assert len(g["within_variant"]) == 2
    assert len(g["across_variant_same_seed"]) == 2
    assert len(g["across_both"]) == 2
    assert sum(len(v) for v in g.values()) == 6
    for r in g["within_variant"]:
        assert r["variant_a"] == r["variant_b"] and r["seed_a"] != r["seed_b"]
    for r in g["across_variant_same_seed"]:
        assert r["variant_a"] != r["variant_b"] and r["seed_a"] == r["seed_b"]
    for r in g["across_both"]:
        assert r["variant_a"] != r["variant_b"] and r["seed_a"] != r["seed_b"]


def test_within_variant_is_never_compared_across_seeds_in_the_signal_class():
    """跨变体那一类**只在同 seed 内** —— 混着比就把 seed 又装回信号里了。"""
    vec = {f"A{s}": _vec("A", s, [1, 0]) for s in (0, 1)}
    vec.update({f"B{s}": _vec("B", s, [0, 1]) for s in (0, 1)})
    g = CV.classify_pairs(vec)
    assert len(g["across_variant_same_seed"]) == 2, "A0-B0 与 A1-B1"
    assert len(g["across_both"]) == 2, "A0-B1 与 A1-B0"


def test_coverage_flags_ragged_seed_sets():
    """参差必须报出来：少一个向量只会让那一格的种内配对从 3 对变 1 对，不报错。"""
    full = {f"{v}-s{s}": _vec(v, s, [1, 0]) for v in ("A", "B") for s in (0, 2, 3)}
    assert CV.coverage(full)["ragged"] is False
    partial = dict(full)
    del partial["B-s2"]
    cov = CV.coverage(partial)
    assert cov["ragged"] is True
    assert cov["per_variant_seeds"]["A"] == [0, 2, 3]
    assert cov["per_variant_seeds"]["B"] == [0, 3]


def test_load_vectors_refuses_mixed_provenance(tmp_path):
    """份量相同但来源不同的向量不能合并 —— 否则表看起来完全正常。"""
    for name, sha in (("a.json", "sha-one"), ("b.json", "sha-two")):
        body = {"amp": "bf16", "n_items": 2, "provenance": {
            "amp": "bf16", "items_sha256": sha, "code_sha256": {"x": "y"},
            "variant": "A", "seed": 0, "checkpoint": "/tmp/a.pt",
            "checkpoint_sha256": "z"},
            "stages": {"L_a_s0": {"hits": [1, 0], "ranks": [1, 3],
                                  "subsets": {k: {"hits": [1, 0], "ranks": [1, 3]}
                                              for k in ("all", "cloze", "code")}}}}
        (tmp_path / name).write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(AssertionError) as e:
        CV.load_vectors(tmp_path)
    assert "items_sha256" in str(e.value)


def test_reconcile_tells_mismatch_apart_from_not_yet_scored(tmp_path):
    """「还没算」与「对不上」必须分开 —— 把前者报成后者是同一类三态错误。

    实测场景：只烟测了 1 档就去看对账表，第一版会把 5 个「缺」报成「不一致」，
    于是一个**通过了**的烟测看起来像管线坏了。
    """
    hist = {"amp": "bf16", "stages": {
        "L_char": {"hits": [1, 1, 0], "ranks": [1, 1, 3]},
        "L_byte": {"hits": [0, 0, 1], "ranks": [3, 3, 1]}}}
    hp = tmp_path / "hist.json"
    hp.write_text(json.dumps(hist), encoding="utf-8")

    only_char = {"L_char_s0": _vec("char", 0, [1, 1, 0])}
    r = CV.reconcile(only_char, hp)
    assert r["n_mismatched"] == 0 and r["n_not_yet_scored"] == 1
    assert r["all_match"] is False, "还没算完就不是 all_match"

    wrong = {"L_char_s0": _vec("char", 0, [1, 1, 1])}
    r2 = CV.reconcile(wrong, hp)
    assert r2["n_mismatched"] == 1 and r2["all_match"] is False
    assert r2["rows"][0]["n_diff_hits"] == 1

    both = {"L_char_s0": _vec("char", 0, [1, 1, 0]),
            "L_byte_s0": _vec("byte", 0, [0, 0, 1])}
    r3 = CV.reconcile(both, hp)
    assert r3["all_match"] is True and r3["n_matched_bitwise"] == 2
