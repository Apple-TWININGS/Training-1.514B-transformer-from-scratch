"""
Bayesian equivalence testing for information-density comparisons.

Implements a Bayes factor (BF01) for the two-sided *equivalence* test
(``H0: effect size within a Region of Practical Equivalence`` vs
``H1: effect size outside it``) under a Cauchy prior on the standardized
effect size ``delta`` (Rouder et al., 2009; Morey & Rouder). A robustness
check across several prior scales (0.5, 0.707, 1.0) is provided so that the
reported BF01 range in the paper can be produced directly.
"""

import warnings
from typing import List, Optional, Tuple

import numpy as np


def _norm_pdf(x, loc: float = 0.0, scale: float = 1.0):
    z = (x - loc) / scale
    return np.exp(-0.5 * z * z) / (scale * np.sqrt(2.0 * np.pi))


def _integrate(f, a: float, b: float, n: int = 20001) -> float:
    """Composite Simpson quadrature over a uniform grid (numpy only)."""
    xs = np.linspace(a, b, n)
    ys = np.asarray(f(xs), dtype=float)
    h = xs[1] - xs[0]
    total = ys[0] + ys[-1] + 4.0 * np.sum(ys[1:-1:2]) + 2.0 * np.sum(ys[2:-2:2])
    return float(total * h / 3.0)


def _cauchy_pdf(delta, scale):
    return 1.0 / (np.pi * scale * (1.0 + (delta / scale) ** 2))


def coherent_effect_size(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Cohen's d and its standard error for two independent samples."""
    n1, n2 = len(x), len(y)
    vx = np.var(x, ddof=1) if n1 > 1 else 0.0
    vy = np.var(y, ddof=1) if n2 > 1 else 0.0
    pooled_var = ((n1 - 1) * vx + (n2 - 1) * vy) / (n1 + n2 - 2)
    pooled_sd = np.sqrt(pooled_var)

    if pooled_sd == 0:
        return 0.0, 0.0, 0.0

    d_obs = (np.mean(x) - np.mean(y)) / pooled_sd
    se_d = np.sqrt(1.0 / n1 + 1.0 / n2)
    return d_obs, se_d, pooled_sd


def bayes_factor_ttest(
    x: np.ndarray,
    y: np.ndarray,
    prior_scale: float = 0.707,
    rope: Tuple[float, float] = (-0.1, 0.1),
) -> dict:
    """
    Bayes factor (BF01) for equivalence between two samples.

    ``H0`` (equivalence) restricts ``delta`` to the ROPE; ``H1`` (difference)
    is the complement. Both hypotheses use the same Cauchy prior renormalized
    over their respective support, so the comparison is a proper Bayes factor
    and ``BF01`` may exceed 1 when the data support equivalence.

    Parameters
    ----------
    x, y : np.ndarray
        Two samples to compare (e.g. per-sequence entropy).
    prior_scale : float
        Cauchy scale ``r`` on the effect size (Rouder et al.'s prior).
    rope : tuple
        Region of Practical Equivalence as ``(lower, upper)`` in Cohen's d.

    Returns
    -------
    dict with keys ``bf01``, ``bf10``, ``d_obs``, ``pooled_std``, ``se_d``,
    ``rope_posterior_prob``, ``prior_scale``, ``rope``, and ``interpretation``.
    """
    d_obs, se_d, pooled_sd = coherent_effect_size(x, y)
    if pooled_sd == 0 or np.isnan(d_obs):
        warnings.warn("Degenerate samples (zero or undefined pooled SD).")
        return {
            "bf01": np.nan,
            "bf10": np.nan,
            "d_obs": d_obs,
            "pooled_std": pooled_sd,
            "se_d": se_d,
            "rope_posterior_prob": np.nan,
            "prior_scale": prior_scale,
            "rope": rope,
            "interpretation": "Undefined (degenerate data)",
        }

    def likelihood(delta):
        return _norm_pdf(d_obs, loc=delta, scale=se_d)

    lo, hi = rope
    # Wide enough window that the Gaussian likelihood & Cauchy tails
    # contribute nothing beyond it.
    width = 20.0

    m_total = _integrate(lambda dl: likelihood(dl) * _cauchy_pdf(dl, prior_scale),
                         -width, width)
    m_rope = _integrate(lambda dl: likelihood(dl) * _cauchy_pdf(dl, prior_scale),
                        lo, hi)
    p_rope = _integrate(lambda dl: _cauchy_pdf(dl, prior_scale), lo, hi)
    p_outside = 1.0 - p_rope
    m_outside = m_total - m_rope

    if p_outside <= 0.0 or m_outside <= 0.0:
        warnings.warn("Cauchy prior places all mass inside the ROPE; BF undefined.")
        return {
            "bf01": np.inf if m_rope > 0 else np.nan,
            "bf10": 0.0,
            "d_obs": d_obs,
            "pooled_std": pooled_sd,
            "se_d": se_d,
            "rope_posterior_prob": min(m_rope / m_total, 1.0) if m_total > 0 else np.nan,
            "prior_scale": prior_scale,
            "rope": rope,
            "interpretation": "Strong evidence for equivalence",
        }

    # Marginal likelihood under each restricted-prior model.
    m_h0 = m_rope / p_rope
    m_h1 = m_outside / p_outside
    bf01 = m_h0 / m_h1 if m_h1 > 0 else np.inf
    bf10 = 1.0 / bf01 if bf01 > 0 else np.inf
    rope_posterior_prob = (m_rope / m_total) if m_total > 0 else np.nan

    interpretation = _interpret_bf01(bf01)
    return {
        "bf01": bf01,
        "bf10": bf10,
        "d_obs": d_obs,
        "pooled_std": pooled_sd,
        "se_d": se_d,
        "rope_posterior_prob": rope_posterior_prob,
        "prior_scale": prior_scale,
        "rope": rope,
        "interpretation": interpretation,
    }


def _interpret_bf01(bf01: float) -> str:
    """Jeffreys (1961) verbal labels applied to BF01 (evidence for H0)."""
    if np.isinf(bf01):
        return "Decisive evidence for equivalence"
    if bf01 > 10:
        return "Strong evidence for equivalence"
    if bf01 > 3:
        return "Substantial evidence for equivalence"
    if bf01 > 1:
        return "Anecdotal evidence for equivalence"
    if bf01 > 1 / 3:
        return "Anecdotal evidence against equivalence"
    if bf01 > 1 / 10:
        return "Substantial evidence against equivalence"
    return "Strong evidence against equivalence"


def robustness_check(
    x: np.ndarray,
    y: np.ndarray,
    prior_scales: Optional[List[float]] = None,
    rope: Tuple[float, float] = (-0.1, 0.1),
) -> dict:
    """
    Run the BF01 computation across multiple Cauchy prior scales.

    Returns
    -------
    dict with ``results`` (per-scale details), ``bf01_range`` (min,max),
    ``robust`` (all categorical interpretations agree), and the aggregated
    ``interpretations`` list.
    """
    if prior_scales is None:
        prior_scales = [0.5, 0.707, 1.0]

    results = []
    for scale in prior_scales:
        res = bayes_factor_ttest(x, y, prior_scale=scale, rope=rope)
        results.append({
            "scale": scale,
            "bf01": res["bf01"],
            "bf10": res["bf10"],
            "interp": res["interpretation"],
        })

    bf01s = [r["bf01"] for r in results if np.isfinite(r["bf01"])]
    interps = [r["interp"] for r in results]
    robust = len(set(interps)) == 1

    return {
        "results": results,
        "bf01_range": (min(bf01s), max(bf01s)) if bf01s else (np.nan, np.nan),
        "robust": robust,
        "interpretations": interps,
    }


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    def _load(path):
        with open(path, "r", encoding="utf-8") as f:
            return np.asarray(json.load(f), dtype=float)

    ap = argparse.ArgumentParser(description="Bayesian equivalence testing (BF01).")
    ap.add_argument("--x", default=None, help="JSON array of values for sample x.")
    ap.add_argument("--y", default=None, help="JSON array of values for sample y.")
    ap.add_argument("--all-pairs", action="store_true",
                    help="Scan data/processed/*_entropy_values.json and test all pairs.")
    ap.add_argument("--output", default="results/tables/bf01.json")
    args = ap.parse_args()

    if args.all_pairs:
        cc_dir = Path("data/processed")
        files = sorted(cc_dir.glob("*_entropy_values.json"))
        if not files:
            raise FileNotFoundError(
                "No *_entropy_values.json found under data/processed. "
                "Run `python scripts/generate_entropy_values.py` first."
            )
        values = {p.stem.replace("_entropy_values", ""): _load(p) for p in files}
        out, pairs = {}, []
        for i, (a, x) in enumerate(values.items()):
            for b, y in list(values.items())[i + 1:]:
                r = robustness_check(x, y)
                res = bayes_factor_ttest(x, y)
                pairs.append({
                    "a": a, "b": b, "d_obs": res["d_obs"],
                    "bf01": res["bf01"], "bf01_range": r["bf01_range"],
                    "robust": r["robust"], "interpretation": res["interpretation"],
                })
        result = {"all_pairs": pairs}
    elif args.x and args.y:
        x, y = _load(args.x), _load(args.y)
        r = robustness_check(x, y)
        result = {
            "x": args.x, "y": args.y,
            "bf01": bayes_factor_ttest(x, y)["bf01"],
            "bf01_range": r["bf01_range"], "robust": r["robust"],
        }
    else:
        np.random.seed(42)
        x = np.random.normal(4.83, 0.11, 1000)
        y = np.random.normal(4.71, 0.08, 1000)
        r = robustness_check(x, y)
        result = {
            "demo": True,
            "bf01": bayes_factor_ttest(x, y)["bf01"],
            "bf01_range": r["bf01_range"], "robust": r["robust"],
        }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nRobustness range: {result.get('bf01_range')}")
    print(f"Wrote -> {out}")
