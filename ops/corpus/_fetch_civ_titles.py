"""抓「文明 / 神话 / 传说 / 失落大陆 / 古文化」类条目标题，供 parquet 过滤。

用户口径（2026-10-29）
----------------------
只做**知识型**：著名博物馆藏品与年代、某某古文化、世界文明几大发源地简介、
亚特兰蒂斯这类传说地名。**不做考古学期刊**，也不堆古籍原文（防文言腔）。

用到的中文维基分类（递归 2 层，cmtype=page）
--------------------------------------------
文明与历史：文明、古代文明、世界历史、各大洲历史
神话传说：神话、传说、各国神话、希腊神话、中国神话、失落城市、传说地名
古文化：考古学文化、史前文化
藏品与文博：博物馆、文物（与已有 wenbo 清单去重）

输出
----
docs/evidence-20261029/zhwiki_civ_titles.txt   （一行一个标题）
docs/evidence-20261029/zhwiki_civ_meta.json     （每个种子的计数，便于对账）
"""
from __future__ import annotations

import json
import pathlib
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

API = "https://zh.wikipedia.org/w/api.php"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)"}
CACHE = pathlib.Path(r"D:\my_projects\_dsh_gpu\_wiki_cache")
CACHE.mkdir(parents=True, exist_ok=True)
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029")

SEEDS = [
    "Category:文明", "Category:古代文明", "Category:世界历史",
    "Category:神话", "Category:传说", "Category:各国神话",
    "Category:希腊神话", "Category:中国神话", "Category:埃及神话",
    "Category:失落城市", "Category:考古学文化", "Category:史前文化",
    "Category:博物馆", "Category:世界遗产",
]


def get(params: dict, tries: int = 5) -> dict:
    key = re.sub(r"[^\w.-]", "_", str(params.get("cmtitle") or params.get("titles") or "x"))[:80]
    cf = CACHE / ("cat_" + key + ".json")
    if cf.exists():
        try:
            return json.loads(cf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    q = urllib.parse.urlencode({**params, "format": "json"})
    delay = 3.0
    for i in range(tries):
        try:
            req = urllib.request.Request(f"{API}?{q}", headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                d = json.loads(r.read().decode("utf-8"))
            cf.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            time.sleep(2.0)
            return d
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                print(f"    ❌ {params.get('cmtitle')}: {type(e).__name__}")
                return {}
            time.sleep(delay)
            delay *= 2
    return {}


def members(cat: str, depth: int = 0, maxdepth: int = 2) -> tuple[set[str], set[str]]:
    """返回 (页面标题, 子分类名)。"""
    pages, subs = set(), set()
    d = get({"action": "query", "list": "categorymembers", "cmtitle": cat,
             "cmlimit": 500, "cmtype": "page|subcat"})
    for m in d.get("query", {}).get("categorymembers", []):
        t = m["title"]
        if t.startswith("Category:") or t.startswith("分类:"):
            subs.add(t)
        else:
            pages.add(t)
    if depth < maxdepth:
        for sc in list(subs)[:12]:            #: 每个种子最多下钻 12 个子分类
            p2, _ = members(sc, depth + 1, maxdepth)
            pages |= p2
    return pages, subs


def main():
    all_pages: set[str] = set()
    per_seed = {}
    for seed in SEEDS:
        print(f"  {seed} …", flush=True)
        ps, subs = members(seed)
        per_seed[seed] = {"pages": len(ps), "subcats": len(subs)}
        all_pages |= ps
        print(f"     {len(ps):,} 篇（{len(subs)} 个子分类）")

    #: 与已有清单去重
    prev = set()
    for name in ("zhwiki_histgeo_titles.txt", "zhwiki_wenbo_titles.txt"):
        p = OUT / name
        if p.is_file():
            prev |= {ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}
    new = all_pages - prev
    print(f"\n合计 {len(all_pages):,} 篇 · 与已有清单重复 {len(all_pages) - len(new):,} · 新增 {len(new):,}")

    dst = OUT / "zhwiki_civ_titles.txt"
    dst.write_text("\n".join(sorted(new)) + "\n", encoding="utf-8")
    (OUT / "zhwiki_civ_meta.json").write_text(json.dumps(
        {"seeds": per_seed, "total_pages": len(all_pages), "new_after_dedup": len(new),
         "note": "只做知识型；不含考古学期刊；标题去重后按码点排序"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写出 {dst}（{len(new):,} 行）")
    print("样例：", sorted(new)[:8])


if __name__ == "__main__":
    main()
