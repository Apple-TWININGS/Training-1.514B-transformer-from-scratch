"""抓 6 个中国大城市的区划（P150 的下级行政区）＋面积(P2046)＋人口(P1082)。

北京沿用已有的 `bj_districts.json`（必须 16 个现役区），这里只补其余城市。
"""
from __future__ import annotations

from _wd_cache import EV, dump, qid, sparql, val

CITIES = [
    ("北京市", "Q956"),
    ("上海市", "Q8686"),
    ("广州市", "Q16572"),
    ("深圳市", "Q15174"),
    ("成都市", "Q30002"),
    ("杭州市", "Q4970"),
    ("南京市", "Q16666"),
]

Q = """
SELECT ?d ?dLabel ?area ?pop ?typeLabel WHERE {
  wd:%s wdt:P150 ?d .
  OPTIONAL { ?d wdt:P2046 ?area }
  OPTIONAL { ?d wdt:P1082 ?pop }
  OPTIONAL { ?d wdt:P31 ?type }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
"""


def main():
    out = {}
    for name, qq in CITIES:
        rows = sparql(Q % qq, f"city_{qq}")
        agg: dict[str, dict] = {}
        for b in rows:
            d = qid(b, "d")
            if not d:
                continue
            r = agg.setdefault(d, {"qid": d, "district": val(b, "dLabel"),
                                   "area": None, "pop": None, "types": []})
            a, p = val(b, "area"), val(b, "pop")
            if a and not r["area"]:
                r["area"] = round(float(a), 2)
            if p and not r["pop"]:
                r["pop"] = int(float(p))
            t = val(b, "typeLabel")
            if t and t not in r["types"]:
                r["types"].append(t)
        ds = list(agg.values())
        with_geo = [x for x in ds if x["area"]]
        print(f"  {name}: {len(ds)} 个下级区划，有面积 {len(with_geo)} 个")
        out[name] = ds

    dump(EV / "wd_cities.json", {
        "source": "Wikidata SPARQL: P150（下级行政区）+ P2046（面积）+ P1082（人口）",
        "cities": out,
    })


if __name__ == "__main__":
    raise SystemExit(main() or 0)
