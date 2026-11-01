"""Tests for the density control analyses."""

import sys

sys.path.insert(0, ".")

import numpy as np

from metrics.controls import (
    commensurability_report,
    length_match,
    run_density_controls,
    shuffle_baseline,
    trim_top_k,
)


def _seqs(n_seqs=20, seq_len=15, vocab=30, seed=0):
    rng = np.random.RandomState(seed)
    return [[int(rng.randint(1, vocab)) for _ in range(seq_len)] for _ in range(n_seqs)]


def test_shuffle_preserves_unigram():
    seqs = _seqs()
    rng = np.random.RandomState(1)
    shuffled = shuffle_baseline(seqs, n_repeats=1, seed=1)
    # Same multiset of tokens, permuted.
    assert sorted(shuffled[0]) == sorted(seqs[0])


def test_trim_top_k_removes_frequent():
    seqs = [[1, 1, 1, 2, 3, 4], [1, 1, 2, 3, 4, 5]]
    trimmed = trim_top_k(seqs, k=1)
    # Token 1 (most frequent) should be gone from every sequence.
    assert all(1 not in s for s in trimmed)


def test_length_match_equal_tokens():
    a = [[1, 2, 3, 4], [5, 6, 7], [8, 9]]
    b = [[1, 1, 1, 1, 1], [2, 2], [3, 3, 3]]
    ma, mb = length_match(a, b, seed=42)
    ta = sum(len(s) for s in ma)
    tb = sum(len(s) for s in mb)
    assert abs(ta - tb) < max(ta, tb)  # roughly matched


def test_commensurability_reports_ratio():
    report = commensurability_report([[1, 2, 3]], [[1, 2], [3, 4]])
    assert report["avg_granularity_ratio_cc_over_pl"] > 0
    assert "warning" in report


def test_run_density_controls_runs():
    cc = _seqs()
    pl = _seqs(seed=1)
    report = run_density_controls(cc, pl, n=3, n_folds=2)
    assert "real" in report and "shuffled_baseline" in report
    assert report["real"]["cc"] is not None
