"""
Robustness / control analyses for the information-density comparison.

The paper's central empirical claim is that Classical Chinese (CC) and
programming languages (PL) are both information-dense (low redundancy). This
module guards that claim against the three most likely confounds a reviewer
will raise:

1. *Token-order structure vs. unigram diversity.*
   ``shuffle_baseline`` destroys word/character order within each sequence
   while preserving the unigram distribution. If the real entropy is well below
   the shuffled baseline, the density signal is driven by genuine n-gram
   structure rather than by the token inventory.

2. *Function-word / high-frequency-token inflation.*
   ``trim_top_k`` drops the k most frequent tokens (in CC, function words such
   as 之/而/于/以; in PL, common keywords/operators) and recomputes entropy.
   If the CC-vs-PL ordering survives, it is not merely a frequency artifact.

3. *Corpus size and token-granularity mismatch.*
   ``length_match`` subsamples to an equal number of tokens across corpora, and
   ``commensurability_report`` quantifies the CC character-level vs PL
   lexeme-level granularity gap, which is the single most attackable
   methodological point in the CC/PL comparison.
"""

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from metrics.entropy import compute_entropy_with_cv


# --------------------------------------------------------------------------- helpers
def _token_counts(token_sequences: List[List[int]]) -> Counter:
    counter = Counter()
    for seq in token_sequences:
        counter.update(seq)
    return counter


def _entropy(seqs: List[List[int]], n: int = 5, n_folds: int = 3) -> float:
    """Cross-validated per-token entropy (bits) for a token corpus."""
    if len(seqs) < n_folds:
        n_folds = max(1, len(seqs))
    try:
        res = compute_entropy_with_cv(seqs, n_values=[n], n_folds=n_folds)
        return float(res[n]["entropy_mean"])
    except Exception:
        return float("nan")


# --------------------------------------------------------------------------- controls
def shuffle_baseline(
    token_sequences: List[List[int]], n_repeats: int = 5, seed: int = 42
) -> List[List[int]]:
    """Permute token order within each sequence, preserving the unigram counts."""
    rng = np.random.RandomState(seed)
    out: List[List[int]] = []
    for _ in range(n_repeats):
        for seq in token_sequences:
            perm = list(seq)
            rng.shuffle(perm)
            out.append(perm)
    return out


def trim_top_k(
    token_sequences: List[List[int]], k: int = 10
) -> List[List[int]]:
    """Remove the k most frequent tokens (function words / common keywords)."""
    counts = _token_counts(token_sequences)
    top_k = {tok for tok, _ in counts.most_common(k)}
    return [[t for t in seq if t not in top_k] for seq in token_sequences]


def length_match(
    a: List[List[int]],
    b: List[List[int]],
    target_tokens: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Subsample two corpora to approximately equal total token counts."""
    rng = np.random.RandomState(seed)
    total_a = sum(len(s) for s in a)
    total_b = sum(len(s) for s in b)
    if target_tokens is None:
        target_tokens = min(total_a, total_b)

    def _greedy_pick(seqs, total, target):
        idx = list(range(len(seqs)))
        rng.shuffle(idx)
        picked, acc = [], 0
        for i in idx:
            picked.append(seqs[i])
            acc += len(seqs[i])
            if acc >= target:
                break
        return picked

    return _greedy_pick(a, total_a, target_tokens), _greedy_pick(b, total_b, target_tokens)


def commensurability_report(
    cc_seqs: List[List[int]], pl_seqs: List[List[int]]
) -> Dict[str, float]:
    """Quantify the CC (character) vs PL (lexeme) granularity gap."""
    def stats(seqs):
        lengths = np.array([len(s) for s in seqs] or [0])
        return float(lengths.mean()), int(len(_token_counts(seqs)))

    cc_avg_len, cc_vocab = stats(cc_seqs)
    pl_avg_len, pl_vocab = stats(pl_seqs)
    ratio = cc_avg_len / pl_avg_len if pl_avg_len else float("inf")
    return {
        "cc_mean_seq_length": cc_avg_len,
        "pl_mean_seq_length": pl_avg_len,
        "cc_vocab_size": cc_vocab,
        "pl_vocab_size": pl_vocab,
        "avg_granularity_ratio_cc_over_pl": ratio,
        "warning": (
            "Token granularity differs substantially (ratio != 1). "
            "Report a matched-granularity sensitivity analysis (e.g. 2-char CC "
            "chunks vs 2-token PL n-grams) or justify the comparison a priori."
            if (ratio > 3 or ratio < 1 / 3) else "Granularity gap is moderate."
        ),
    }


def run_density_controls(
    cc_seqs: List[List[int]],
    pl_seqs: List[List[int]],
    n: int = 5,
    n_folds: int = 3,
    top_k: int = 10,
    seed: int = 42,
) -> Dict:
    """Compare real vs shuffled vs top-k-trimmed vs length-matched entropy."""
    real_cc = _entropy(cc_seqs, n=n, n_folds=n_folds)
    real_pl = _entropy(pl_seqs, n=n, n_folds=n_folds)

    shuffled = {name: _entropy(s, n=n, n_folds=n_folds) for name, s in [
        ("cc", shuffle_baseline(cc_seqs, seed=seed)),
        ("pl", shuffle_baseline(pl_seqs, seed=seed)),
    ]}

    trimmed = {name: _entropy(s, n=n, n_folds=n_folds) for name, s in [
        ("cc", trim_top_k(cc_seqs, top_k)),
        ("pl", trim_top_k(pl_seqs, top_k)),
    ]}

    cc_m, pl_m = length_match(cc_seqs, pl_seqs, seed=seed)
    matched = {
        "cc": _entropy(cc_m, n=n, n_folds=n_folds),
        "pl": _entropy(pl_m, n=n, n_folds=n_folds),
    }

    return {
        "n": n,
        "real": {"cc": real_cc, "pl": real_pl, "cc_minus_pl": real_cc - real_pl},
        "shuffled_baseline": dict(shuffled),
        "topk_trimmed": dict(trimmed),
        "length_matched": dict(matched),
        "commensurability": commensurability_report(cc_seqs, pl_seqs),
        "interpretation": {
            "cc_below_shuffled": real_cc < shuffled["cc"],
            "pl_below_shuffled": real_pl < shuffled["pl"],
            "gap_survives_shuffle": (
                (real_cc - real_pl) - (shuffled["cc"] - shuffled["pl"])
                if np.isfinite(shuffled["cc"]) and np.isfinite(shuffled["pl"])
                else float("nan")
            ),
        },
    }


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    with open("data/processed/cc_tokens.json", "r", encoding="utf-8") as f:
        cc = json.load(f)
    with open("data/processed/python_tokens.json", "r", encoding="utf-8") as f:
        pl = json.load(f)

    report = run_density_controls(cc, pl)
    print(json.dumps(report, indent=2, default=str))
