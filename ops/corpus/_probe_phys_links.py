"""看 phys.libretexts.org 的 HTML 里到底怎么链到书（只读诊断）。"""
from __future__ import annotations

import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}


def get(u: str) -> str:
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read().decode("utf-8", "replace")


for u in ("https://phys.libretexts.org/Bookshelves", "https://phys.libretexts.org/"):
    try:
        h = get(u)
    except Exception as e:  # noqa: BLE001
        print(u, "ERR", e)
        continue
    hrefs = re.findall(r'''href=["']([^"']+)["']''', h)
    cand = [x for x in hrefs if "ookshel" in x]
    print(f"\n{u} · html {len(h)} · hrefs {len(hrefs)} · 含 Bookshelves {len(cand)}")
    seen = set()
    for x in cand:
        if x in seen:
            continue
        seen.add(x)
        print("   ", x[:110])
        if len(seen) >= 10:
            break
    # 顺带看看页面里有没有 sitemap / 目录类链接
    for pat in ("sitemap", "SiteMap", "Table_of_Contents", "toc"):
        n = len([x for x in hrefs if pat.lower() in x.lower()])
        if n:
            print(f"   [{pat}] {n} 条")
