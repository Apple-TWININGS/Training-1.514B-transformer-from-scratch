"""抓「朝代年表」的 Wikidata 侧：起止年 + 前驱(P155) / 后继(P156)。

维基百科《中国朝代》表格给出教科书年表（`_parse_dynasty_table.py`），
Wikidata 这侧只用来补前驱/后继，并作为年表的交叉校验。
"""
from __future__ import annotations

from _wd_cache import EV, dump, qid, sparql, val

Q = """
SELECT ?s ?sLabel ?inc ?dis ?fol ?folLabel ?fob ?fobLabel WHERE {
  {
    ?s wdt:P31 wd:Q12857432 .
  } UNION {
    ?s wdt:P31 wd:Q50068795 .
  } UNION {
    ?s wdt:P31/wdt:P279* wd:Q3024240 ; wdt:P17 wd:Q148 .
  }
  OPTIONAL { ?s wdt:P571 ?inc }
  OPTIONAL { ?s wdt:P576 ?dis }
  OPTIONAL { ?s wdt:P155 ?fol }
  OPTIONAL { ?s wdt:P156 ?fob }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
LIMIT 2000
"""


def main():
    rows = sparql(Q, "dyn_wd_full")
    print(f"  Wikidata 返回 {len(rows)} 行")

    recs: dict[str, dict] = {}
    for b in rows:
        s = qid(b, "s")
        if not s:
            continue
        r = recs.setdefault(s, {
            "qid": s, "name": val(b, "sLabel"),
            "start": val(b, "inc"), "end": val(b, "dis"),
            "follows": [], "followed_by": [],
        })
        for key, src in (("follows", "fol"), ("followed_by", "fob")):
            v = val(b, f"{src}Label")
            if v and v not in r[key]:
                r[key].append(v)

    out = list(recs.values())
    print(f"  去重 {len(out)} 个政权实体")
    for r in out[:5]:
        print("   ", r)

    dump(EV / "wd_dynasties.json", {
        "source": "Wikidata SPARQL: P31∈{Q12857432 中国朝代, Q50068795 历史上的中华国家} ∪ (Q3024240 历史国家 ∧ P17=Q148)",
        "rows": out,
    })


if __name__ == "__main__":
    raise SystemExit(main() or 0)
