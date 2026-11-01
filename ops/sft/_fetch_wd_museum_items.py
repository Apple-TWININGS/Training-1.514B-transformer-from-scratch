"""抓中国博物馆的藏品（P195 = 收藏于）及其年代(P571)/作者(P170)。

策略
----
Wikidata 里中国博物馆的 P195 关联总数约 115 万条，且高度集中在少数超大馆
（最大的两家各 25 万条）。为了「覆盖尽量多的馆」而不是被两三家垄断，先按馆
统计藏品数，再**每馆限量取样**：大馆取 24 件，中小馆取 16 件。

对每个馆单独发一条 SPARQL（带 VALUES 单值），请求间隔由 `_wd_cache` 强制 ≥2s，
结果全部落盘缓存，重跑不再打网络。
"""
from __future__ import annotations

from _wd_cache import EV, STATS, dump, qid, sparql, val

MUSEUM_COUNT = """
SELECT ?m (COUNT(?x) AS ?c) WHERE {
  ?m wdt:P31/wdt:P279* wd:Q33506 ; wdt:P17 wd:Q148 .
  ?x wdt:P195 ?m .
}
GROUP BY ?m
"""

LABELS = """
SELECT ?m ?mLabel ?cityLabel WHERE {
  VALUES ?m { %s }
  OPTIONAL { ?m wdt:P131 ?city }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
"""

ITEMS = """
SELECT ?m ?x ?xLabel ?inc ?cr ?crLabel WHERE {
  VALUES ?m { wd:%s }
  ?x wdt:P195 ?m .
  OPTIONAL { ?x wdt:P571 ?inc }
  OPTIONAL { ?x wdt:P170 ?cr }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
LIMIT %d
"""

#: 带明确年代（P571）的藏品——用来出「X 是什么年代的」题，全量约 900 条
DATED = """
SELECT ?x ?xLabel ?m ?mLabel ?d WHERE {
  ?m wdt:P31/wdt:P279* wd:Q33506 ; wdt:P17 wd:Q148 .
  ?x wdt:P195 ?m ; wdt:P571 ?d .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
"""

TOP = 400          #: 取藏品数最多的前 N 家（实际有 P195 记录的馆只有几十家）
PER_BIG = 150      #: 大馆每馆取样数
PER_SMALL = 80     #: 中小馆每馆取样数
ROW_LIMIT = 900    #: 每馆向 SPARQL 要的候选行数（要来的行里中文字幕覆盖率不高）


def has_cjk(s: str | None) -> bool:
    return bool(s) and any("\u4e00" <= ch <= "\u9fff" for ch in s)


def main():
    counts = [(qid(b, "m"), int(val(b, "c"))) for b in sparql(MUSEUM_COUNT, "mus_counts")]
    counts = [c for c in counts if c[0]]
    counts.sort(key=lambda x: -x[1])
    print(f"  有藏品记录的中国博物馆 {len(counts)} 家；总数 {sum(c for _, c in counts):,} 条")

    picked = counts[:TOP]
    print(f"  取样范围：前 {len(picked)} 家（最大 {picked[0][1]:,}，最小 {picked[-1][1]:,}）")

    qids = [q for q, _ in picked]
    labels = {}
    for i in range(0, len(qids), 60):
        chunk = qids[i:i + 60]
        rows = sparql(LABELS % " ".join(f"wd:{q}" for q in chunk), f"mus_labels_{i}")
        for b in rows:
            q = qid(b, "m")
            if q and q not in labels:
                labels[q] = {"name": val(b, "mLabel"), "city": val(b, "cityLabel")}
        print(f"    标签 {i + len(chunk)}/{len(qids)}")

    recs, per_museum = [], {}
    for idx, (q, c) in enumerate(picked, 1):
        lab = labels.get(q, {})
        if not lab.get("name"):
            continue
        limit = PER_BIG if c > 5000 else PER_SMALL
        try:
            rows = sparql(ITEMS % (q, ROW_LIMIT), f"mus_items2_{q}")
        except Exception as e:  # noqa: BLE001
            print(f"    [{idx}] {lab['name']} 抓取失败：{type(e).__name__}")
            continue
        seen = set()
        for b in rows:
            x = qid(b, "x")
            name = val(b, "xLabel")
            if not x or x in seen:
                continue
            if not has_cjk(name):      #: 只要中文名，避免中英混排的题干
                continue
            seen.add(x)
            rec = {"museum_qid": q, "museum": lab["name"],
                   "city": lab.get("city"), "item": name, "item_qid": x}
            inc = val(b, "inc")
            if inc:
                rec["inc"] = inc
            cr = val(b, "crLabel")
            if cr and cr != name:
                rec["creator"] = cr
            recs.append(rec)
            if len(seen) >= limit:
                break
        per_museum[lab["name"]] = len(seen)
        if idx % 20 == 0:
            print(f"    {idx}/{len(picked)} 馆，累计藏品 {len(recs):,}")

    print(f"  藏品记录 {len(recs):,} 条，覆盖 {sum(1 for v in per_museum.values() if v)} 家馆")

    print("  抓带年代的藏品（P571）…")
    dated = []
    for b in sparql(DATED, "mus_dated"):
        x, name = qid(b, "x"), val(b, "xLabel")
        if not x or not has_cjk(name):
            continue
        rec = {"museum_qid": qid(b, "m"), "museum": val(b, "mLabel"),
               "item": name, "item_qid": x, "inc": val(b, "d")}
        dated.append(rec)
    seen = set()
    dated = [r for r in dated if not (r["item_qid"] in seen or seen.add(r["item_qid"]))]
    print(f"  带年代藏品 {len(dated):,} 条")

    dump(EV / "wd_museum_items.json", {
        "source": "Wikidata SPARQL: ?x wdt:P195 ?museum（P195 收藏于），含 P571 年代 / P170 作者",
        "museums_total_with_items": len(counts),
        "museums_sampled": len(per_museum),
        "rows": recs,
        "dated": dated,
        "per_museum": per_museum,
    })
    print("  STATS", STATS)


if __name__ == "__main__":
    raise SystemExit(main() or 0)
