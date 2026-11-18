# -*- coding: utf-8 -*-
"""README 里的 CI / σ 表：只依赖逐维题数，不依赖任何模型分数。

对每个维度 n，给：
  * σ = sqrt(p(1-p)/n) 在 p=0.5 时的值（最坏情况）；
  * 95% Wilson 区间半宽（p=0.5 与 p=0.8）。
这样引用方知道「差几题算噪声」，而不是拿 ±1 题当结论。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
MAN = json.loads((PKG / "items/manifest.json").read_text(encoding="utf-8"))
Z = 1.959963984540054


def wilson_half(p, n):
    den = 1 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / den
    half = Z / den * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return center, half


def main() -> int:
    L = ["# 逐维样本量与噪声（CI / σ）\n",
         "> 由 `build/stats.py` 从 `items/manifest.json` 重算；不含任何模型分数。\n",
         "| 维度 | n | σ(p=0.5) | 95% CI 半宽(p=0.5) | 95% CI 半宽(p=0.8) |",
         "|---|---:|---:|---:|---:|"]
    for d, n in MAN["by_dim"].items():
        sig = math.sqrt(0.25 / n)
        _, h50 = wilson_half(0.5, n)
        _, h80 = wilson_half(0.8, n)
        L.append(f"| {d} | {n} | {sig * 100:.2f} pp | {h50 * 100:.2f} pp | {h80 * 100:.2f} pp |")
    n = MAN["total"]
    sig = math.sqrt(0.25 / n)
    _, h50 = wilson_half(0.5, n)
    _, h80 = wilson_half(0.8, n)
    L.append(f"| **合计** | **{n}** | {sig * 100:.2f} pp | {h50 * 100:.2f} pp | {h80 * 100:.2f} pp |")
    L.append("")
    L.append("读法：n=25 的 code 维，p=0.8 时 95% 半宽约 "
             f"{wilson_half(0.8, 25)[1] * 100:.1f} pp —— 差 4–5 题就是噪声。")
    L.append("所以 README 不把 610/846 的总分当排行榜，只当冒烟信号。")
    out = "\n".join(L) + "\n"
    (PKG / "stats.md").write_text(out, encoding="utf-8", newline="\n")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
