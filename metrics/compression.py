"""
Lempel-Ziv compression ratio computation with bootstrap confidence intervals.

Implements Stage 1 of the Unified Syntax-Entropy Model (USEM). Compression
ratio (compressed_bytes / original_bytes) is used as a secondary measure of
information density alongside n-gram entropy.
"""

import warnings
from typing import Callable, Dict, List, Optional, Tuple

import lzma
import numpy as np
import zlib


def lz77_compress(text: str) -> float:
    """Compress text with LZ77 (zlib deflate). Returns compressed/original."""
    if not text:
        return 1.0
    original = text.encode("utf-8")
    if len(original) == 0:
        return 1.0
    compressed = zlib.compress(original, level=9)
    return len(compressed) / len(original)


def lzma_compress(text: str) -> float:
    """Alternative compression using LZMA, for comparison against LZ77."""
    if not text:
        return 1.0
    original = text.encode("utf-8")
    if len(original) == 0:
        return 1.0
    compressed = lzma.compress(original)
    return len(compressed) / len(original)


def compute_window_compression(
    text: str,
    window_size: int = 500,
    n_windows: int = 1000,
    random_seed: int = 42,
    compress_func: Callable[[str], float] = lz77_compress,
    n_bootstrap: int = 1000,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """
    Compute compression ratios for random contiguous windows of ``text``.

    Returns a tuple of (ratios: np.ndarray, (ci_lower, ci_upper)) where the
    CI is a 95% bootstrap interval over the window means.
    """
    rng = np.random.RandomState(random_seed)
    tokens = list(text)
    n_tokens = len(tokens)

    if n_tokens < window_size:
        warnings.warn(
            f"Text length ({n_tokens}) < window_size ({window_size}); using full text."
        )
        ratio = compress_func(text)
        return np.array([ratio]), (ratio, ratio)

    ratios = np.empty(n_windows, dtype=float)
    for i in range(n_windows):
        start = rng.randint(0, n_tokens - window_size)
        window = "".join(tokens[start:start + window_size])
        ratios[i] = compress_func(window)

    # Bootstrap 95% CI of the *mean* compression ratio.
    bootstrap_means = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.choice(n_windows, n_windows, replace=True)
        bootstrap_means[i] = np.mean(ratios[idx])

    ci_lower = np.percentile(bootstrap_means, 2.5)
    ci_upper = np.percentile(bootstrap_means, 97.5)
    return ratios, (float(ci_lower), float(ci_upper))


def compute_corpus_compression_stats(
    corpus_text: str,
    window_size: int = 500,
    n_windows: int = 1000,
    use_lzma: bool = False,
    n_bootstrap: int = 1000,
) -> Dict[str, float]:
    """Compression statistics (mean, std, CI, extrema) for one corpus."""
    compress_func = lzma_compress if use_lzma else lz77_compress
    ratios, ci = compute_window_compression(
        corpus_text,
        window_size=window_size,
        n_windows=n_windows,
        compress_func=compress_func,
        n_bootstrap=n_bootstrap,
    )
    return {
        "mean": float(np.mean(ratios)),
        "std": float(np.std(ratios)),
        "median": float(np.median(ratios)),
        "min": float(np.min(ratios)),
        "max": float(np.max(ratios)),
        "ci_lower": ci[0],
        "ci_upper": ci[1],
        "n_windows": int(len(ratios)),
    }


def compare_compression_across_corpora(
    corpus_dict: Dict[str, str],
    window_size: int = 500,
    n_windows: int = 1000,
) -> Dict[str, Dict[str, float]]:
    """Compare compression ratios across many corpora given as name->text."""
    results = {}
    for name, text in corpus_dict.items():
        print(f"Processing {name}...")
        results[name] = compute_corpus_compression_stats(
            text, window_size=window_size, n_windows=n_windows
        )
    return results


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Compute LZ compression stats for a corpus.")
    ap.add_argument("--data", default="data/raw/cc_corpus/zuo_zhuan.txt",
                    help="Path to a plain-text corpus file.")
    ap.add_argument("--window-size", type=int, default=500)
    ap.add_argument("--windows", type=int, default=1000)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--lzma", action="store_true")
    ap.add_argument("--output", default="results/tables/compression.json")
    args = ap.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()

    stats = compute_corpus_compression_stats(
        text,
        window_size=args.window_size,
        n_windows=args.windows,
        use_lzma=args.lzma,
        n_bootstrap=args.bootstrap,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Mean compression ratio: {stats['mean']:.4f} +/- {stats['std']:.4f}")
    print(f"95% CI: [{stats['ci_lower']:.4f}, {stats['ci_upper']:.4f}]")
    print(f"Wrote -> {out}")
