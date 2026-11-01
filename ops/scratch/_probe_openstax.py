# -*- coding: utf-8 -*-
"""探查 OpenStax 取数路径：CMS API 字段 / 正文 HTML / PDF 链接。只读，不下大文件。"""
import json
import re
import urllib.request

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def get(u: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40).read()


d = json.loads(get("https://openstax.org/apps/cms/api/v2/pages/?type=books.Book&slug=chemistry-2e&fields=*"))
it = d["items"][0]
print("FULL KEYS:", sorted(it.keys()))
for k, v in it.items():
    if any(s in k.lower() for s in ("pdf", "slug", "licen", "download")):
        print("  ", k, "=", str(v)[:200])

html = get("https://openstax.org/books/chemistry-2e/pages/1-unit-introduction").decode("utf-8", "replace")
print("html bytes", len(html))
pdf_re = re.compile(r"https://[^\"'<> ]+?\.pdf")
print("pdf links:", pdf_re.findall(html)[:6])
print("data-type=page:", html.count('data-type="page"'), " <math:", html.count("<math"))
