"""抓「化学 / 物理」类条目标题（与文明/神话清单合并后一起过滤 parquet）。

与 `_fetch_civ_titles.py` 同一套缓存与退避机制，输出另一份清单。
"""
from __future__ import annotations

import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

API = "https://zh.wikipedia.org/w/api.php"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)"}
CACHE = pathlib.Path(r"D:\my_projects\_dsh_gpu\_wiki_cache")
CACHE.mkdir(parents=True, exist_ok=True)
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029")

SEEDS = [
    #: 化学
    "Category:化学", "Category:无机化学", "Category:有机化学", "Category:物理化学",
    "Category:分析化学", "Category:化学元素", "Category:化合物", "Category:化学工业",
    #: 物理
    "Category:物理学", "Category:力学", "Category:热力学", "Category:电磁学",
    "Category:光学", "Category:量子力学", "Category:相对论", "Category:凝聚态物理",
    "Category:粒子物理学", "Category:物理学家", "Category:物理定律",
]


def get(params: dict, tries: int = 5) -> dict:
    key = re.sub(r"[^\w.-]", "_", str(params.get("cmtitle") or "x"))[:80]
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


def members(cat: str, depth: int = 0, maxdepth: int = 2) -> set[str]:
    pages, subs = set(), set()
    d = get({"action": "query", "list": "categorymembers", "cmtitle": cat,
             "cmlimit": 500, "cmtype": "page|subcat"})
    for m in d.get("query", {}).get("categorymembers", []):
        t = m["title"]
        (subs if t.startswith(("Category:", "分类:")) else pages).add(t)
    if depth < maxdepth:
        for sc in list(subs)[:15]:
            pages |= members(sc, depth + 1, maxdepth)
    return pages


def main():
    allp, per = set(), {}
    for seed in SEEDS:
        print(f"  {seed} …", flush=True)
        ps = members(seed)
        per[seed] = len(ps)
        allp |= ps
        print(f"     {len(ps):,} 篇", flush=True)

    prev = set()
    for name in ("zhwiki_histgeo_titles.txt", "zhwiki_wenbo_titles.txt",
                 "zhwiki_civ_titles.txt"):
        p = OUT / name
        if p.is_file():
            prev |= {ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}
    new = allp - prev
    dst = OUT / "zhwiki_sci_titles.txt"
    dst.write_text("\n".join(sorted(new)) + "\n", encoding="utf-8")
    (OUT / "zhwiki_sci_meta.json").write_text(json.dumps(
        {"seeds": per, "total": len(allp), "new_after_dedup": len(new)},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n合计 {len(allp):,} 篇 · 与已有清单重复 {len(allp)-len(new):,} · 新增 {len(new):,}")
    print(f"写出 {dst}")
    print("样例：", sorted(new)[:6])


if __name__ == "__main__":
    main()
