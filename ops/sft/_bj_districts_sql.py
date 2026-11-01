"""北京 16 区：用 Wikidata 反查（P131=北京）+ 「区」字过滤 + 对账。

之前用 `P31 = 某类` 猜 QID 失败了；改成「所有位于北京的实体」再按标签过滤，更稳。
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request

EP = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)",
      "Accept": "application/sparql-results+json"}
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\bj_districts.json")

Q = """
SELECT ?d ?dLabel ?area ?pop ?code WHERE {
  ?d wdt:P131 wd:Q956 .
  OPTIONAL { ?d wdt:P2046 ?area }
  OPTIONAL { ?d wdt:P1082 ?pop }
  OPTIONAL { ?d wdt:P442 ?code }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
"""


def main():
    for i in range(4):
        try:
            req = urllib.request.Request(
                EP, data=urllib.parse.urlencode({"query": Q}).encode(),
                headers=UA, method="POST")
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.loads(r.read().decode("utf-8"))
            break
        except Exception as e:  # noqa: BLE001
            print(f"  重试 {i+1}/4: {type(e).__name__}")
            time.sleep(5 * (i + 1))
    else:
        raise SystemExit("SPARQL 失败")

    rows = d["results"]["bindings"]
    print(f"位于北京的实体 {len(rows)} 个")
    districts, others = [], 0
    for b in rows:
        lab = (b.get("dLabel") or {}).get("value") or ""
        area = (b.get("area") or {}).get("value")
        pop = (b.get("pop") or {}).get("value")
        if lab.endswith("区") and 2 <= len(lab) <= 5:
            districts.append({"区": lab,
                              "面积km2": round(float(area), 2) if area else None,
                              "人口": int(float(pop)) if pop else None})
        else:
            others += 1
    #: 去重（同一区可能多条）
    seen, uniq = set(), []
    for x in districts:
        if x["区"] in seen:
            continue
        seen.add(x["区"])
        uniq.append(x)
    uniq.sort(key=lambda x: -(x["面积km2"] or 0))
    print(f"过滤出「XX区」{len(uniq)} 个（其它 {others} 个：乡镇/街道等）")
    print(f"{'区':10s}{'面积km2':>10s}{'人口':>12s}")
    for x in uniq:
        print(f"{x['区']:10s}{(x['面积km2'] or 0):>10.2f}{(x['人口'] or 0):>12,}")

    ok = len(uniq) == 16
    print(f"\n对账：{len(uniq)} 个区（官方 16）→ {'✅ 一致' if ok else '⚠️ 不等，需人工核对'}")
    OUT.write_text(json.dumps({"count": len(uniq), "ok": ok, "districts": uniq,
                               "entities_in_beijing": len(rows)}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"写出 {OUT}")


if __name__ == "__main__":
    main()
