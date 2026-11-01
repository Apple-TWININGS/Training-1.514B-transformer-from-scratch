"""`research/gen_metrics.py` 的手算用例 —— 生成侧标尺的每个定义都要能被复算。

⚠️ 这些断言全部**手算可验**：循环、末尾重复块、n-gram 重复率、等字节截断。
没有一条依赖模型或语料，所以它们能独立地为「标尺的定义」背书。
"""

from __future__ import annotations

import math
import pathlib
import sys

import pytest

PROJECT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.gen_metrics import (  # noqa: E402
    equal_bytes_metrics,
    longest_cycle,
    longest_repeated_substring_len,
    ngram_rep,
    payload_metrics_at,
    tail_repeat_block,
    token_cycle,
    truncate_bytes,
)


@pytest.mark.parametrize("s, want", [
    ("", (0, 1)),
    ("abcd", (0, 1)),
    ("xababab", (2, 3)),
    ("aaaa", (1, 4)),
    ("xxxx", (1, 4)),
    ("abcabc", (3, 2)),
    ("abcabcabc", (3, 3)),
])
def test_tail_repeat_block(s, want):
    assert tail_repeat_block(s) == want


def test_tail_repeat_block_prefers_longest():
    # 4 个 "ab" 是最长的末尾重复块；"abab" 换周期写法后仍应报 (2, 4)
    assert tail_repeat_block("zz" + "ab" * 4) == (2, 4)


def test_longest_cycle_punctuation_loop():
    # 今天新发现的失败模式：bpe-32000 贪心掉进 `《》、` 循环
    assert longest_cycle("《》、" * 80) == (240, 80)
    assert longest_cycle("一二三四五") == (0, 0)
    assert longest_cycle("ab" * 2, min_reps=3) == (0, 0)


def test_longest_cycle_unit_predicate():
    got, reps = longest_cycle("正文" + "，。" * 9, unit_max=6, min_reps=5,
                              unit_ok=lambda u: all(not c.isalnum() for c in u))
    assert (got, reps) == (18, 9)


def test_token_cycle_is_granularity_free():
    assert token_cycle([1, 2, 1, 2, 1, 2, 7]) == (6, 3)
    assert token_cycle([1, 1, 1]) == (3, 3)
    assert token_cycle([]) == (0, 0)


@pytest.mark.parametrize("s, want", [("abcabc", 3), ("abcdef", 0), ("", 0)])
def test_lrs(s, want):
    assert longest_repeated_substring_len(s) == want


def test_ngram_rep():
    assert ngram_rep("aaaa", 3) == pytest.approx(0.5)     # ["aaa","aaa"] → 1 − 1/2
    assert ngram_rep("abcd", 3) == pytest.approx(0.0)
    assert math.isnan(ngram_rep("ab", 3))


def test_truncate_bytes_never_splits_a_character():
    assert truncate_bytes("中文字", 4) == "中"
    assert truncate_bytes("中文字", 3) == "中"
    assert truncate_bytes("中文字", 100) == "中文字"


def test_payload_metrics_pairs_length_with_dedup():
    """长度必须**成对**给出：原始字数与折叠末尾重复块后的字数。"""
    m = payload_metrics_at("中。文" + "《》、" * 80, list(range(20)), n_tokens=20)
    assert m["n_chars"] == 243
    assert m["punct_cycle_chars"] == 240
    assert m["tail_unit"], 3
    assert m["n_chars_eff"] == 6                 # 243 − 3*(80−1)
    assert m["tail_removed"] == 237


def test_payload_metrics_drops_replacement_chars():
    m = payload_metrics_at("中国\ufffd", [1, 2], n_tokens=2)
    assert m["n_chars_raw"] == 3 and m["n_repl"] == 1 and m["n_chars"] == 2


def test_equal_bytes_budget_is_honoured():
    out = equal_bytes_metrics("中" * 300)
    assert out["n_bytes@b192"] == 192
    assert out["n_chars@b192"] == 64
    assert out["cjk_ratio@b192"] == pytest.approx(1.0)
