# -*- coding: utf-8 -*-
"""Count zh-wikipedia articles in the history / geography / archaeology / museum /
world-heritage category subtrees, using only the MediaWiki API (no dump download).

Method (all numbers measured, cache in ops/corpus/_cache/):
  * BFS over 分类: (Category:) namespace, depth <= DEPTH, cap N categories
  * one `list=categorymembers&cmtype=subcat` call per parent to enumerate children
  * one batched `prop=categoryinfo` call per 50 categories for size/pages/subcats
  * `siteinfo&siprop=statistics` for the article-count denominator
  * a few `generator=categorymembers&prop=revisions&rvprop=size` calls to measure
    the average byte size of articles inside each domain (vs. the whole-wiki baseline)

Throttle: 2.1 s between requests to zh.wikipedia.org (task requires >= 2 s),
exponential backoff on 429/5xx, every response cached, so the run is resumable.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

API = "https://zh.wikipedia.org/w/api.php"
INTERVAL = 2.1
DEPTH = 2
CAP = 480

SEEDS = [
    # 历史 / 地理 / 考古 主体
    "Category:中国历史",
    "Category:中国地理",
    "Category:考古学",
    "Category:中国考古",
    "Category:中国历史地理",
    "Category:中国古代史",
    "Category:中国朝代",
    "Category:文物",
    "Category:古建筑",
    # 博物馆 / 世界遗产 / 遗址（任务 4）
    "Category:博物馆",
    "Category:世界遗产",
    "Category:中国世界遗产",
    "Category:考古遗址",
    "Category:文物保护单位",
]

STATE = os.path.join(_net.CACHE, "zhwiki_cats_state.json")


def api(params: dict) -> dict:
    params = dict(params)
    params.setdefault("format", "json")
    params.setdefault("formatversion", 2)
    url = API + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    return _net.fetch_json(url, min_interval=INTERVAL, timeout=90)


def list_subcats(cat: str) -> list[str]:
    subs: list[str] = []
    cont: dict = {}
    while True:
        params = {"action": "query", "list": "categorymembers", "cmtitle": cat,
                  "cmtype": "subcat", "cmlimit": "500"}
        params.update(cont)
        data = api(params)
        subs += [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
        if "continue" not in data:
            break
        cont = data["continue"]
    return subs


def batch_info(titles: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(titles), 50):
        chunk = titles[i:i + 50]
        data = api({"action": "query", "prop": "categoryinfo",
                    "titles": "|".join(chunk)})
        for page in data.get("query", {}).get("pages", []):
            info = page.get("categoryinfo") or {}
            out[page["title"]] = {
                "size": info.get("size", 0), "pages": info.get("pages", 0),
                "subcats": info.get("subcats", 0), "files": info.get("files", 0),
            }
    return out


def site_statistics() -> dict:
    data = api({"action": "query", "meta": "siteinfo", "siprop": "statistics"})
    return data["query"]["statistics"]


def article_sizes(cat: str | None, limit: int = 50) -> dict:
    """Mean revision size (bytes) of `limit` articles, optionally from a category."""
    pages: list[int] = []
    if cat:
        params = {"action": "query", "generator": "categorymembers", "gcmtitle": cat,
                  "gcmtype": "page", "gcmlimit": str(limit),
                  "prop": "revisions", "rvprop": "size", "rvslots": "main"}
    else:
        params = {"action": "query", "generator": "random", "grnnamespace": "0",
                  "grnlimit": str(limit),
                  "prop": "revisions", "rvprop": "size", "rvslots": "main"}
    data = api(params)
    for p in data.get("query", {}).get("pages", []):
        revs = p.get("revisions") or []
        if revs:
            pages.append(revs[0].get("size", 0))
    pages = [p for p in pages if p > 0]
    return {"cat": cat or "<random>", "n": len(pages),
            "mean_bytes": round(sum(pages) / len(pages), 1) if pages else None,
            "median_bytes": sorted(pages)[len(pages) // 2] if pages else None}


def main() -> None:
    t0 = time.time()
    stats = site_statistics()
    print("articles:", stats.get("articles"), "pages:", stats.get("pages"))

    # resumable BFS, level by level
    level = {s: 0 for s in SEEDS}
    owner = {s: s for s in SEEDS}         # first seed that reached a category
    children: dict[str, list[str]] = {}
    for lvl in range(DEPTH):
        frontier = [c for c, d in level.items() if d == lvl and c not in children]
        print(f"== level {lvl}: expanding {len(frontier)} categories")
        for k, cat in enumerate(frontier):
            if len(level) >= CAP:
                print(f"  cap {CAP} reached, stop expanding at {cat}")
                break
            children[cat] = list_subcats(cat)
            for sub in children[cat]:
                if sub not in level:
                    level[sub] = lvl + 1
                    owner[sub] = owner[cat]
            if k % 20 == 0:
                print(f"  {k + 1}/{len(frontier)} {cat} -> +{len(children[cat])} "
                      f"(total {len(level)}, {time.time() - t0:.0f}s)")
                with open(STATE, "w", encoding="utf-8") as fh:
                    json.dump({"level": level, "owner": owner, "children": children},
                              fh, ensure_ascii=False)
        # persist after each level
        with open(STATE, "w", encoding="utf-8") as fh:
            json.dump({"level": level, "owner": owner, "children": children},
                      fh, ensure_ascii=False)

    all_cats = sorted(level)
    print(f"== collecting categoryinfo for {len(all_cats)} categories")
    info = batch_info(all_cats)
    missing = [c for c in all_cats if c not in info]
    print("missing categoryinfo:", len(missing), missing[:5])

    # subtree totals per seed (avoid double counting: each cat counted once, by owner)
    per_seed: dict[str, dict] = {}
    for cat, seed in owner.items():
        rec = per_seed.setdefault(seed, {"categories": 0, "pages": 0, "subcats": 0})
        rec["categories"] += 1
        i = info.get(cat, {})
        rec["pages"] += i.get("pages", 0)
        rec["subcats"] += i.get("subcats", 0)

    union_pages = sum(info.get(c, {}).get("pages", 0) for c in all_cats)

    # article-size probes: domain vs whole-wiki baseline
    sizes = [article_sizes(None)]
    for cat in ("Category:中国历史", "Category:中国地理", "Category:考古学",
                "Category:世界遗产", "Category:博物馆", "Category:文物"):
        sizes.append(article_sizes(cat))
    print(json.dumps(sizes, ensure_ascii=False, indent=1))

    out = {
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "api": API,
        "zhwiki_articles": stats.get("articles"),
        "zhwiki_pages": stats.get("pages"),
        "depth": DEPTH, "cap": CAP, "interval_s": INTERVAL,
        "categories_visited": len(all_cats),
        "subtree_pages_union": union_pages,
        "subtree_pages_union_share_of_articles": round(union_pages / stats["articles"], 4),
        "per_seed": per_seed,
        "article_size_probes": sizes,
        "category_info": info,
    }
    _net.save("zhwiki_cats.json", out)
    print(json.dumps({k: out[k] for k in (
        "zhwiki_articles", "categories_visited", "subtree_pages_union",
        "subtree_pages_union_share_of_articles", "per_seed")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
