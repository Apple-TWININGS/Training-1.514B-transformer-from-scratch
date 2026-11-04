r"""统计 Gutenberg 37 个 parquet 里各 LOC 大类的书数与 token 占比（只读 METADATA，不碰正文）。

动机：用户问「逻辑/推理/辩论/哲学要不要有」。Gutenberg 的 `METADATA.locc`（美国国会分类号）
首字母 B = Philosophy/Psychology/Religion，可据此从已下载的 6.6B 英文公版书里**单独切出哲学子集**，
不用重新采集。这里先量一下这个子集有多大，再决定值不值得。

用法：
    python ops/corpus/_gut_locc_stats.py --dir D:\_gut_parquet
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

import pyarrow.parquet as pq

NAMES = {
    "A": "general", "B": "philosophy/religion", "C": "history", "D": "world history",
    "E": "US history", "F": "local history", "G": "geo/anthro", "H": "social sciences",
    "J": "political science", "K": "law", "L": "education", "M": "music", "N": "fine arts",
    "P": "language/literature", "Q": "science", "R": "medicine", "S": "agriculture",
    "T": "technology", "U": "military", "V": "naval", "Z": "bibliography",
}


def locc_of(meta: str) -> str:
    try:
        d = json.loads(meta)
    except Exception:
        return ""
    v = d.get("locc") or ""
    if isinstance(v, list):
        v = v[0] if v else ""
    return str(v).strip().upper()[:1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Gutenberg LOC 大类统计")
    ap.add_argument("--dir", default=r"D:\_gut_parquet")
    args = ap.parse_args()

    files = sorted(pathlib.Path(args.dir).glob("*.parquet"))
    books = collections.Counter()
    meta_samples: dict[str, str] = {}
    rows = 0
    for p in files:
        pf = pq.ParquetFile(p)
        tbl = pf.read(columns=["METADATA"], use_threads=False)
        for m in tbl.column(0).to_pylist():
            rows += 1
            k = locc_of(m) or "?"
            books[k] += 1
            if k not in meta_samples:
                meta_samples[k] = (m or "")[:160]
    total = sum(books.values())
    print(f"文件 {len(files)} / 书 {total}")
    print(f"{'LOC':<4}{'类别':<24}{'本数':>7}{'占比':>8}")
    for k, n in books.most_common():
        print(f"{k:<4}{NAMES.get(k, k if k != '?' else '未知'):<24}{n:>7}{n / total:>7.1%}")
    print("\n样例（各类首本书的 METADATA 头）:")
    for k in ("B", "P", "Q", "?"):
        if k in meta_samples:
            print(f"  {k}: {meta_samples[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
