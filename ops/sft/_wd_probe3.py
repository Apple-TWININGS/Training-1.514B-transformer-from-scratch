"""探针 2：维基百科「中国朝代」列表 + 世界遗产字段 + 城市区划。

只读；结果进 `_cache/`。
"""
from __future__ import annotations

import json
import sys

from _wd_cache import EV, sparql, val, qid, wiki_api


def wiki_page(title: str, tag: str):
    r = wiki_api({"action": "parse", "page": title, "prop": "wikitext", "formatversion": "2"},
                 tag)
    if "error" in r:
        print("  wiki error:", r["error"])
        return ""
    return r["parse"]["wikitext"]


def main():
    which = sys.argv[1:] or ["wiki", "whs", "districts"]

    if "wiki" in which:
        print("=== 中国朝代 wikitext ===")
        txt = wiki_page("中国朝代", "zh_dynasties")
        print("  chars:", len(txt))
        p = EV / "_zh_dynasties.wikitext"
        p.write_text(txt, encoding="utf-8")
        print("  写出", p)
        print(txt[:3000])

    if "whs" in which:
        print("\n=== 世界遗产：P1435 语句 + 限定符 ===")
        q = """
SELECT ?s ?sLabel ?st ?d ?typeLabel ?countryLabel WHERE {
  ?s p:P1435 ?st . ?st ps:P1435 wd:Q9259 .
  OPTIONAL { ?st pq:P585 ?d }
  OPTIONAL { ?s wdt:P31 ?type }
  OPTIONAL { ?s wdt:P17 ?country }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
} LIMIT 40
"""
        for b in sparql(q, "whs_stmt"):
            print("   ", val(b, "sLabel"), "|", val(b, "d"), "|", val(b, "typeLabel"),
                  "|", val(b, "countryLabel"))

    if "districts" in which:
        print("\n=== 上海/广州 区划 ===")
        q = """
SELECT ?d ?dLabel ?area ?pop ?typeLabel WHERE {
  VALUES ?city { wd:Q8686 wd:Q16572 }
  ?d wdt:P131 ?city .
  OPTIONAL { ?d wdt:P2046 ?area }
  OPTIONAL { ?d wdt:P1082 ?pop }
  OPTIONAL { ?d wdt:P31 ?type }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
} LIMIT 200
"""
        rows = sparql(q, "districts_probe")
        print("  rows", len(rows))
        for b in rows[:40]:
            print("   ", val(b, "dLabel"), "|", val(b, "typeLabel"), "|", val(b, "area"),
                  "|", val(b, "pop"))


if __name__ == "__main__":
    raise SystemExit(main() or 0)
