"""补全：把中国世界遗产（87）与博物馆（300）的**全量**结构化数据拉下来存好。"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request

EP = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)",
      "Accept": "application/sparql-results+json"}
EV = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028")

Q_WHS = """
SELECT ?s ?sLabel ?year WHERE {
  ?s wdt:P1435 wd:Q9259 ; wdt:P17 wd:Q148 .
  OPTIONAL { ?s wdt:P580 ?year }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
"""
Q_MUS = """
SELECT ?m ?mLabel ?cityLabel WHERE {
  ?m wdt:P31/wdt:P279* wd:Q33506 ; wdt:P17 wd:Q148 .
  OPTIONAL { ?m wdt:P131 ?city }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
LIMIT 1000
"""


def run(q: str, tries: int = 4):
    for i in range(tries):
        try:
            req = urllib.request.Request(EP, data=urllib.parse.urlencode({"query": q}).encode(),
                                         headers=UA, method="POST")
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))["results"]["bindings"]
        except Exception as e:  # noqa: BLE001
            print(f"    重试 {i+1}/{tries}: {type(e).__name__}")
            time.sleep(6 * (i + 1))
    return []


def main():
    out = {}
    for name, q in (("whs_china", Q_WHS), ("museums_cn", Q_MUS)):
        print(f"=== {name} ===")
        rows = run(q)
        clean = []
        for b in rows:
            lab = (b.get(name[0] + "Label") or {}).get("value")  #: 简化：取 Label 结尾
            lab = lab or (b.get("sLabel") or {}).get("value") or (b.get("mLabel") or {}).get("value")
            if not lab:
                continue
            rec = {"name": lab}
            if "year" in b:
                rec["year"] = b["year"]["value"][:4]
            if "cityLabel" in b:
                rec["city"] = b["cityLabel"]["value"]
            clean.append(rec)
        #: 去重
        seen, uniq = set(), []
        for r in clean:
            if r["name"] in seen:
                continue
            seen.add(r["name"])
            uniq.append(r)
        print(f"  {len(rows)} 行 → 去重后 {len(uniq)} 条")
        for r in uniq[:3]:
            print(f"    {r}")
        out[name] = uniq
        time.sleep(3)

    p = EV / "wikidata_full.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {p}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
