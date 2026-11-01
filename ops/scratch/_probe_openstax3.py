# -*- coding: utf-8 -*-
"""探查 OpenStax CMS API 的列表页行为：fields=* 能否一次拉全 + 分页。"""
import json
import urllib.request

UA = {"User-Agent": "Mozilla/5.0"}


def get(u: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()


base = "https://openstax.org/apps/cms/api/v2/pages/?type=books.Book"
for q in (
    "&fields=*&limit=500",
    "&fields=*&limit=100",
    "&limit=100&fields=slug,title",
    "&fields=*",
):
    try:
        d = json.loads(get(base + q))
        items = d.get("items", [])
        meta = d.get("meta", {})
        k0 = sorted(items[0].keys()) if items else []
        print(f"{q:34s} items={len(items):3d} total={meta.get('total_count')} keys={k0[:8]}")
    except Exception as e:
        print(f"{q:34s} ERR {type(e).__name__} {str(e)[:100]}")
