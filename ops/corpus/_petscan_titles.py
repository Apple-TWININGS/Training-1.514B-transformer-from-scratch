# -*- coding: utf-8 -*-
"""Materialise zh-wikipedia title lists for the history/geography/archaeology and
museum/heritage subsets, using PetScan (server-side category-tree traversal).

Why PetScan and not the MediaWiki API: `list=categorymembers` gives direct members
only (these trees are 4-6 levels deep), and CirrusSearch `deepcat:` returns a COUNT
but its result list is capped by the 10k search-offset limit, so it cannot be paged
through for 100k+ titles. PetScan walks the tree on WM Cloud and returns every page
in one JSON response (with revision size `len`).

Outputs (in docs/evidence-20261029/):
  zhwiki_histgeo_titles.txt       保守：中国历史 ∪ 中国地理 ∪ 考古学
  zhwiki_histgeo_titles_wide.txt  宽松：+ 中国古代史/中国朝代/文物/博物馆/世界遗产/文物保护单位
  zhwiki_wenbo_titles.txt         博物馆 ∪ 世界遗产 ∪ 文物保护单位 ∪ 文物
  _petscan_meta.json              per-seed counts + depth-saturation check
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "docs", "evidence-20261029")

HISTGEO = ["中国历史", "中国地理", "考古学"]
WIDE_EXTRA = ["中国古代史", "中国朝代", "文物", "博物馆", "世界遗产", "文物保护单位"]
WENBO = ["博物馆", "世界遗产", "文物保护单位", "文物"]
DEPTH = 5
INTERVAL = 3.0


def petscan(cat: str, depth: int = DEPTH) -> list[dict]:
    url = ("https://petscan.wmcloud.org/?language=zh&project=wikipedia&categories="
           + urllib.parse.quote(cat)
           + f"&depth={depth}&format=json&doit=1&ns[0]=1&output_limit=0")
    raw = _net.fetch(url, min_interval=INTERVAL, timeout=900)
    data = json.loads(raw)
    return data["*"][0]["a"]["*"]


def write_titles(path: str, titles) -> dict:
    uniq = sorted(set(titles))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:   # no BOM
        for t in uniq:
            fh.write(t + "\n")
    size = os.path.getsize(path)
    print(f"  wrote {os.path.basename(path)}: {len(uniq):,} lines, {size / 1e6:.2f} MB")
    return {"path": path, "lines": len(uniq), "bytes": size}


def main() -> None:
    meta: dict = {"depth": DEPTH, "seeds": {}, "depth_check": {}}

    per_seed: dict[str, dict[str, int]] = {}     # seed -> {title: bytes}
    for cat in HISTGEO + WIDE_EXTRA:
        t0 = time.time()
        pages = petscan(cat)
        per_seed[cat] = {p["title"]: p.get("len", 0) for p in pages}
        meta["seeds"][cat] = {
            "pages": len(pages),
            "bytes_sum": sum(p.get("len", 0) for p in pages),
            "secs": round(time.time() - t0, 1),
        }
        print(f"{cat}: {len(pages):,} pages, "
              f"{sum(p.get('len', 0) for p in pages) / 1e9:.2f} GB wikitext, "
              f"{time.time() - t0:.1f}s")

    # does depth 5 already exhaust the tree? compare 中国历史 depth 4 vs 5
    small = petscan("中国历史", depth=4)
    meta["depth_check"]["中国历史_depth4"] = len(small)
    meta["depth_check"]["中国历史_depth5"] = len(per_seed["中国历史"])
    print(f"depth check 中国历史: 4 -> {len(small):,}, 5 -> {len(per_seed['中国历史']):,}")

    histgeo = set().union(*(set(per_seed[c]) for c in HISTGEO))
    wide = set().union(*(set(per_seed[c]) for c in HISTGEO + WIDE_EXTRA))
    wenbo = set().union(*(set(per_seed[c]) for c in WENBO))

    meta["files"] = {}
    meta["files"]["histgeo"] = write_titles(
        os.path.join(OUT, "zhwiki_histgeo_titles.txt"), histgeo)
    meta["files"]["histgeo_wide"] = write_titles(
        os.path.join(OUT, "zhwiki_histgeo_titles_wide.txt"), wide)
    meta["files"]["wenbo"] = write_titles(
        os.path.join(OUT, "zhwiki_wenbo_titles.txt"), wenbo)

    # title-length-based char estimate for the conservative set (wikitext bytes;
    # plain text after HF conversion is ~0.45x of wikitext bytes -> see report §1.3)
    bytes_sum = sum(per_seed[c].get(t, 0) for c in HISTGEO for t in histgeo)
    meta["histgeo_bytes_sum"] = bytes_sum
    meta["wenbo_bytes_sum"] = sum(per_seed[c].get(t, 0) for c in WENBO for t in wenbo)
    print(f"histgeo union wikitext = {bytes_sum / 1e9:.2f} GB; "
          f"wenbo union = {meta['wenbo_bytes_sum'] / 1e9:.2f} GB")

    with open(os.path.join(OUT, "_petscan_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print("meta:", os.path.join(OUT, "_petscan_meta.json"))


if __name__ == "__main__":
    main()
