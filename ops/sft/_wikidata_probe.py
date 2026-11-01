"""Wikidata 可行性验证：历史/地理/博物馆/北京城市知识能不能拉到结构化数据。

目标（每条都要能对账，不靠编）：
    ① 中国朝代年表：朝代名 + 起止年 + 前驱/后继
    ② 世界遗产（中国）：名称 + 列入年份 + 所在地
    ③ 博物馆藏品（抽样）：名称 + 年代 + 收藏于
    ④ 北京行政区划：16 区 + 各区面积/人口
    ⑤ 北京高校：名称 + 所在区

用 SPARQL（query.wikidata.org），只读，带 UA 与限速。
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request

EP = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)", "Accept": "application/sparql-results+json"}
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\wikidata_probe.json")

QUERIES = {
    "dynasties_cn": """
SELECT ?dyn ?dynLabel ?start ?end WHERE {
  ?dyn wdt:P31 wd:Q178561 .
  OPTIONAL { ?dyn wdt:P571 ?start }
  OPTIONAL { ?dyn wdt:P576 ?end }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
} LIMIT 200
""",
    "beijing_districts": """
SELECT ?d ?dLabel ?area ?pop WHERE {
  ?d wdt:P31 wd:Q1365152 ;
     wdt:P131* wd:Q956 .
  OPTIONAL { ?d wdt:P2046 ?area }
  OPTIONAL { ?d wdt:P1082 ?pop }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
} LIMIT 100
""",
    "whs_china": """
SELECT ?s ?sLabel ?year WHERE {
  ?s wdt:P1435 wd:Q9259 ;
     wdt:P17 wd:Q148 .
  OPTIONAL { ?s wdt:P580 ?year }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
} LIMIT 200
""",
    "museums_cn": """
SELECT ?m ?mLabel ?city WHERE {
  ?m wdt:P31/wdt:P279* wd:Q33506 ;
     wdt:P17 wd:Q148 .
  OPTIONAL { ?m wdt:P131 ?city }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,en". }
} LIMIT 300
""",
}


def run(q: str, tries: int = 4):
    for i in range(tries):
        try:
            req = urllib.request.Request(EP, data=urllib.parse.urlencode({"query": q}).encode(),
                                         headers=UA, method="POST")
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"    重试 {i+1}/{tries}: {type(e).__name__}")
            time.sleep(5 * (i + 1))
    return None


def main():
    out = {}
    for name, q in QUERIES.items():
        print(f"\n=== {name} ===", flush=True)
        t0 = time.time()
        d = run(q)
        if not d:
            print("  ❌ 失败")
            out[name] = {"ok": False}
            continue
        rows = d.get("results", {}).get("bindings", [])
        out[name] = {"ok": True, "rows": len(rows),
                     "sample": rows[:5]}
        print(f"  ✅ {len(rows)} 行 · {time.time()-t0:.0f}s")
        for b in rows[:3]:
            vals = {k: v.get("value") for k, v in b.items()}
            print(f"     {vals}")
        time.sleep(2)

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")
    ok = sum(1 for v in out.values() if v.get("ok"))
    print(f"可行性：{ok}/{len(QUERIES)} 类能拉到结构化数据")


if __name__ == "__main__":
    main()
