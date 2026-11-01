"""探针：确认 Wikidata 上「朝代 / 世界遗产 / 藏品 / 城市区划」到底该怎么查。

只读。结果落到 `_cache/`，正式抓取脚本复用同一缓存。
"""
from __future__ import annotations

import sys

from _wd_cache import STATS, sparql, val

Q = {}

#: ① 已有朝代实体的 P31 / P571 / P576 / P155 / P156 长什么样
Q["dyn_p31"] = """
SELECT ?s ?sLabel ?p ?pLabel WHERE {
  VALUES ?s { wd:Q7183 wd:Q7209 wd:Q9683 wd:Q9903 wd:Q1142623 wd:Q8201 }
  ?s wdt:P31 ?p .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
"""

#: ② 世界遗产 故宫 的 P1435 语句 + 限定符（找「列入年份」到底挂哪）
Q["whs_probe"] = """
SELECT ?p ?pLabel ?v ?vLabel ?q ?qLabel ?qv WHERE {
  wd:Q80290 ?pq ?v .
  ?prop wikibase:claim ?p ; wikibase:statementProperty ?pq .
  OPTIONAL { ?pv wikibase:qualifier ?q ; wikibase:qualifierValue ?qv .
             FILTER(?pv = ?st) }
  ?st ?pq ?v .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
} LIMIT 60
"""

#: ③ historical country(Q3024240) 且 P17=中国，带起止年
Q["dyn_hc"] = """
SELECT ?s ?sLabel ?start ?end WHERE {
  ?s wdt:P31/wdt:P279* wd:Q3024240 ; wdt:P17 wd:Q148 .
  OPTIONAL { ?s wdt:P580 ?start } OPTIONAL { ?s wdt:P582 ?end }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
} LIMIT 400
"""

#: ④ 全球世界遗产（P1435=Q9259）计数
Q["whs_count"] = """
SELECT (COUNT(DISTINCT ?s) AS ?c) WHERE { ?s wdt:P1435 wd:Q9259 }
"""

#: ⑤ 中国博物馆的藏品数量（P195 = museum）
Q["mus_items_count"] = """
SELECT (COUNT(DISTINCT ?x) AS ?c) WHERE {
  ?m wdt:P31/wdt:P279* wd:Q33506 ; wdt:P17 wd:Q148 .
  ?x wdt:P195 ?m .
}
"""

#: ⑥ 上海的区划
Q["sh_districts"] = """
SELECT ?d ?dLabel ?area ?pop WHERE {
  ?d wdt:P131 wd:Q8686 .
  OPTIONAL { ?d wdt:P2046 ?area }
  OPTIONAL { ?d wdt:P1082 ?pop }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
} LIMIT 60
"""


def main():
    which = sys.argv[1:] or list(Q)
    for k in which:
        print(f"\n=== {k} ===")
        try:
            rows = sparql(Q[k], k)
        except Exception as e:  # noqa: BLE001
            print("  失败:", type(e).__name__, e)
            continue
        print(f"  rows={len(rows)}")
        for b in rows[:12]:
            print("   ", {x: val(b, x) for x in b if x != "p" and x != "q"})
    print("\nSTATS", STATS)


if __name__ == "__main__":
    raise SystemExit(main() or 0)
