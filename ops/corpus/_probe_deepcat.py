# -*- coding: utf-8 -*-
"""Measure how many zh-wikipedia articles sit under the history / geography /
archaeology / museum / world-heritage category subtrees, server-side.

Why not BFS: MediaWiki APIs only list direct category members, and these subtrees are
4-6 levels deep (中国历史 -> 中国各时期历史 -> 中国各朝代 -> 各朝代人物 ...). A BFS is
either tiny or thousands of requests. CirrusSearch's `deepcat:` keyword traverses the
subcategory tree on the server (depth 5 by default) and returns totalhits in ONE call.

Caveat recorded in the output: when a subtree has too many categories the search
backend applies only a subset and warns; those numbers are lower bounds.

Also samples article byte sizes with srprop=size at several offsets (search order is
not random, so offsets are used to spread the sample).
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

API = "https://zh.wikipedia.org/w/api.php"
INTERVAL = 2.2

SEEDS = ["中国历史", "中国地理", "考古学", "中国古代史", "中国朝代", "文物",
         "博物馆", "世界遗产", "文物保护单位", "历史地理"]

PAIRS = [("中国历史", "中国地理"), ("中国历史", "考古学"), ("中国地理", "考古学")]


def search(q: str, limit: int = 1, offset: int = 0, size: bool = False) -> dict:
    params = {"action": "query", "format": "json", "formatversion": 2,
              "list": "search", "srsearch": q, "srnamespace": "0",
              "srlimit": str(limit), "srprop": "size" if size else ""}
    if offset:
        params["sroffset"] = str(offset)
    url = API + "?" + urllib.parse.urlencode(params)
    return _net.fetch_json(url, min_interval=INTERVAL, timeout=120)


def main() -> None:
    out: dict = {"per_seed": {}, "pairs": {}, "triple": {}, "size_samples": {}}

    for seed in SEEDS:
        d = search(f'deepcat:"{seed}"')
        info = d.get("query", {}).get("searchinfo", {})
        warn = d.get("warnings", {}).get("search", {})
        out["per_seed"][seed] = {
            "hits": info.get("totalhits"),
            "warn": list(warn.values())[0][:120] if warn else None,
        }
        print(f"{seed}: {info.get('totalhits')} {out['per_seed'][seed]['warn'] or ''}")

    for a, b in PAIRS:
        d = search(f'deepcat:"{a}" deepcat:"{b}"')
        n = d.get("query", {}).get("searchinfo", {}).get("totalhits")
        out["pairs"][f"{a}&{b}"] = n
        print(f"{a} AND {b}: {n}")

    d = search('deepcat:"中国历史" deepcat:"中国地理" deepcat:"考古学"')
    out["triple"]["历史&地理&考古"] = d.get("query", {}).get("searchinfo", {}).get("totalhits")
    print("triple:", out["triple"])

    # article byte-size sampling inside each subtree (search order != random -> 3 offsets)
    for seed in SEEDS[:8]:
        sizes = []
        for off in (0, 2000, 20000):
            d = search(f'deepcat:"{seed}"', limit=50, offset=off, size=True)
            for hit in d.get("query", {}).get("search", []):
                if hit.get("size"):
                    sizes.append(hit["size"])
        if sizes:
            sizes.sort()
            out["size_samples"][seed] = {
                "n": len(sizes),
                "mean_bytes": round(sum(sizes) / len(sizes), 1),
                "median_bytes": sizes[len(sizes) // 2],
            }
            print(f"  size {seed}: n={len(sizes)} mean={out['size_samples'][seed]['mean_bytes']}")

    _net.save("zhwiki_deepcat.json", out)
    print("saved: ops/corpus/_cache/zhwiki_deepcat.json")


if __name__ == "__main__":
    main()
