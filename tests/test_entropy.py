"""Tests for the unified syntax-entropy model (entropy, compression, bootstrap, Bayer)."""

import sys

sys.path.insert(0, ".")

import numpy as np

from metrics.bayesian_equivalence import bayes_factor_ttest, robustness_check
from metrics.bootstrap import bias_corrected_percentile_ci
from metrics.compression import compute_window_compression, lz77_compress
from metrics.entropy import NGramLanguageModel, compute_entropy_with_cv


def _synthetic(n_seqs=30, seq_len=25, vocab=40, seed=0):
    rng = np.random.RandomState(seed)
    return [[int(rng.randint(1, vocab)) for _ in range(seq_len)] for _ in range(n_seqs)]


def test_lz77_compress():
    ratio = lz77_compress("hello world" * 100)
    assert 0 < ratio < 1


def test_window_compression():
    rng = np.random.RandomState(0)
    text = "".join(chr(97 + rng.randint(0, 26)) for _ in range(2000))
    ratios, ci = compute_window_compression(text, window_size=50, n_windows=30)
    assert len(ratios) == 30
    # Ratios are positive; short incompressible windows may exceed 1 (zlib header).
    assert np.all(ratios > 0)
    assert 0 < ci[0] <= ci[1]


def test_bootstrap_ci():
    res = bias_corrected_percentile_ci(np.random.normal(0.37, 0.02, 200).tolist())
    assert res["ci_lower"] < res["estimate"] < res["ci_upper"]


def test_ngram_model_runs():
    model = NGramLanguageModel(n=2, smoothing=0.1)
    model.train([[1, 2, 3, 1, 2, 3]])
    assert model.vocab_size > 0


def test_entropy_value_range():
    results = compute_entropy_with_cv(_synthetic(), n_values=[3], n_folds=3)
    assert 0 < results[3]["entropy_mean"] < 10


def test_perplexity():
    data = [[1, 2, 3, 4, 5] for _ in range(10)]
    results = compute_entropy_with_cv(data, n_values=[3], n_folds=2)
    assert results[3]["perplexity_mean"] > 1


def test_bayes_factor_positive():
    x = np.random.normal(0, 1, 100)
    y = np.random.normal(0.05, 1, 100)
    r = bayes_factor_ttest(x, y)
    assert r["bf01"] > 0
    assert r["bf10"] > 0
    assert isinstance(r["interpretation"], str)


def test_robustness_check():
    x = np.random.normal(0, 1, 100)
    y = np.random.normal(0.05, 1, 100)
    r = robustness_check(x, y)
    assert len(r["results"]) == 3
    assert len(r["bf01_range"]) == 2


def test_bayes_rejects_big_difference():
    x = np.random.normal(4.83, 0.11, 1000)
    y = np.random.normal(4.51, 0.08, 1000)
    r = bayes_factor_ttest(x, y)
    assert r["bf01"] < 1.0  # strong difference -> not equivalent
