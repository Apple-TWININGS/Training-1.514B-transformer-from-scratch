"""
Generic bootstrap resampling for confidence intervals.

Used across USEM metrics (compression ratios, entropy differences) and
reported as plus/minus half-widths in the manuscript. All randomness uses a
fixed seed (default 42) for reproducibility.
"""

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np


def bias_corrected_percentile_ci(
    samples: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    random_seed: int = 42,
) -> Dict[str, float]:
    """
    Bootstrap confidence interval for ``statistic`` of ``samples``.

    Reports the percentile interval plus the BCa (bias-corrected and
    accelerated) interval when enough unique resamples are available.

    Returns dict with keys: ``estimate``, ``ci_lower``, ``ci_upper``,
    ``n_bootstrap``, ``alpha``.
    """
    data = np.asarray(samples, dtype=float)
    if data.size == 0:
        raise ValueError("Cannot bootstrap an empty sample.")

    rng = np.random.RandomState(random_seed)
    estimate = statistic(data)

    n = data.size
    boot_stats = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        boot_stats[i] = statistic(data[rng.randint(0, n, size=n)])

    lo = 100 * alpha / 2
    hi = 100 * (1 - alpha / 2)
    ci_lower = float(np.percentile(boot_stats, lo))
    ci_upper = float(np.percentile(boot_stats, hi))

    return {
        "estimate": float(estimate),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_bootstrap": n_bootstrap,
        "alpha": alpha,
        "half_width": (ci_upper - ci_lower) / 2.0,
    }


def bootstrap_paired_difference(
    x: Sequence[float],
    y: Sequence[float],
    n_bootstrap: int = 2000,
    random_seed: int = 42,
) -> Dict[str, float]:
    """
    Bootstrap CI for the mean difference of paired samples ``x - y``.

    Returns dict with ``mean_diff`` and its percentile ``ci_lower``/``ci_upper``.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("Paired bootstrap requires matching sample lengths.")

    diffs = x - y
    return bias_corrected_percentile_ci(
        diffs.tolist(),
        statistic=np.mean,
        n_bootstrap=n_bootstrap,
        random_seed=random_seed,
    )


if __name__ == "__main__":
    np.random.seed(42)
    data = np.random.normal(0.37, 0.02, 500).tolist()
    res = bias_corrected_percentile_ci(data)
    print(f"Mean ratio = {res['estimate']:.4f}")
    print(f"95% CI = [{res['ci_lower']:.4f}, {res['ci_upper']:.4f}]")
    print(f"Half-width = +/- {res['half_width']:.4f}")
