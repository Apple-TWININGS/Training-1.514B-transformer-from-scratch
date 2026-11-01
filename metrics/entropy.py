"""
n-gram entropy and perplexity with cross-validation.

Implements Stage 1 of the USEM. A simple n-gram language model with Laplace
smoothing is trained on token sequences and the held-out per-token entropy
(bits) / perplexity is reported for n = 3, 5, 7.
"""

import warnings
from collections import Counter, defaultdict
from typing import Dict, Iterator, List, Tuple

import numpy as np


def kfold_indices(
    n: int, n_folds: int, shuffle: bool = True, random_state: int = 42
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) pairs for n-fold cross-validation (numpy only)."""
    rng = np.random.RandomState(random_state)
    indices = np.arange(n)
    if shuffle:
        rng.shuffle(indices)
    fold_size = n // n_folds
    for fold in range(n_folds):
        start = fold * fold_size
        end = start + fold_size
        val_idx = indices[start:end]
        train_idx = np.concatenate([indices[:start], indices[end:]])
        yield train_idx, val_idx


class NGramLanguageModel:
    """n-gram language model with additive (Laplace) smoothing."""

    def __init__(self, n: int = 5, smoothing: float = 0.1):
        assert n >= 1, "n must be >= 1"
        self.n = n
        self.smoothing = smoothing
        self.ngram_counts = defaultdict(Counter)
        self.context_counts = defaultdict(int)
        self.vocab_size = 0

    def train(self, tokens: List[List[int]]):
        self.ngram_counts.clear()
        self.context_counts.clear()
        all_tokens = set()

        for seq in tokens:
            # Pad with a reserved index 0 for the boundary token.
            padded = [0] * (self.n - 1) + list(seq) + [0]
            for i in range(len(padded) - self.n + 1):
                context = tuple(padded[i:i + self.n - 1])
                token = padded[i + self.n - 1]
                self.ngram_counts[context][token] += 1
                self.context_counts[context] += 1
            all_tokens.update(seq)

        self.vocab_size = len(all_tokens) + 1  # +1 for the boundary/unknown token

    def log_probability(self, context: tuple, token: int) -> float:
        count_ngram = self.ngram_counts.get(context, {}).get(token, 0)
        count_context = self.context_counts.get(context, 0)
        numerator = count_ngram + self.smoothing
        denominator = count_context + self.smoothing * self.vocab_size
        if denominator == 0:
            return -np.inf
        return np.log(numerator / denominator)

    def sequence_log_probability(self, tokens: List[int]) -> float:
        padded = [0] * (self.n - 1) + list(tokens) + [0]
        total = 0.0
        for i in range(len(padded) - self.n + 1):
            context = tuple(padded[i:i + self.n - 1])
            token = padded[i + self.n - 1]
            lp = self.log_probability(context, token)
            if lp == -np.inf:
                return -np.inf
            total += lp
        return total

    def entropy(self, tokens: List[List[int]]) -> float:
        """Per-token empirical entropy in bits over a set of sequences."""
        total_log_prob = 0.0
        total_tokens = 0
        for seq in tokens:
            lp = self.sequence_log_probability(seq)
            if lp == -np.inf:
                continue
            total_log_prob += lp
            total_tokens += len(seq)
        if total_tokens == 0:
            return np.nan
        return -total_log_prob / total_tokens / np.log(2)

    def perplexity(self, tokens: List[List[int]]) -> float:
        h = self.entropy(tokens)
        if np.isnan(h) or np.isinf(h):
            return np.inf
        return 2 ** h


def compute_entropy_with_cv(
    token_sequences: List[List[int]],
    n_values: List[int] = (3, 5, 7),
    n_folds: int = 5,
    smoothing: float = 0.1,
) -> Dict[int, Dict[str, float]]:
    """
    Cross-validated n-gram entropy / perplexity for several ``n``.

    Returns ``{n: {entropy_mean, entropy_std, perplexity_mean, perplexity_std}}``.
    """
    sequences = list(token_sequences)
    if len(sequences) < n_folds:
        warnings.warn(
            f"Only {len(sequences)} sequences for {n_folds} folds; using 1-fold."
        )
        n_folds = 1

    results: Dict[int, Dict[str, float]] = {}
    for n in n_values:
        entropies, perplexities = [], []
        for train_idx, val_idx in kfold_indices(len(sequences), n_folds):
            train_data = [sequences[i] for i in train_idx]
            val_data = [sequences[i] for i in val_idx]
            model = NGramLanguageModel(n=n, smoothing=smoothing)
            model.train(train_data)
            h = model.entropy(val_data)
            pp = model.perplexity(val_data)
            if not np.isnan(h) and not np.isinf(h):
                entropies.append(h)
                perplexities.append(pp)

        results[n] = {
            "entropy_mean": float(np.mean(entropies)) if entropies else np.nan,
            "entropy_std": float(np.std(entropies)) if entropies else np.nan,
            "perplexity_mean": float(np.mean(perplexities)) if perplexities else np.nan,
            "perplexity_std": float(np.std(perplexities)) if perplexities else np.nan,
        }

    return results


def load_corpus_token_sequences(corpus_path: str, tokenizer) -> List[List[int]]:
    """Tokenize a raw corpus text file into integer token sequences."""
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()
    return tokenizer.tokenize_to_sequences(text)


if __name__ == "__main__":
    import argparse
    import csv
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Compute cross-validated n-gram entropy.")
    ap.add_argument("--data", default="data/processed/cc_tokens.json",
                    help="JSON list of integer token sequences.")
    ap.add_argument("--n", nargs="+", type=int, default=[3, 5, 7])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--output", default="results/tables/entropy.csv")
    args = ap.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        seqs = json.load(f)

    results = compute_entropy_with_cv(seqs, n_values=args.n, n_folds=args.folds,
                                      smoothing=args.smoothing)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "entropy_mean", "entropy_std", "perplexity_mean", "perplexity_std"])
        for n, m in results.items():
            writer.writerow([n, m["entropy_mean"], m["entropy_std"],
                             m["perplexity_mean"], m["perplexity_std"]])
    for n, m in results.items():
        print(f"{n}-gram: entropy {m['entropy_mean']:.4f} +/- {m['entropy_std']:.4f}, "
              f"perplexity {m['perplexity_mean']:.2f}")
    print(f"Wrote -> {out}")
