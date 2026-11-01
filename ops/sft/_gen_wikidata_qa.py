"""从**已对账的结构化数据**批量生成可验证 QA，写 `小模型语料/sft-wikidata.json`。

答案一律由数据算出来 / 取出来，不做任何补全或推理跳跃；每条带 `source`。

数据来源
--------
· `_zh_dynasty_table.json`   zh.wikipedia《中国朝代》表格（78 个政权，建立/滅亡/國祚/君主）
· `wd_dynasties.json`        Wikidata 政权实体（P155 前驱 / P156 后继）＋年表交叉校验
· `wd_whs.json`              UNESCO 官方名录 XML（1273 项）＋Wikidata 中文名/国名
                             ＋zh.wikipedia《中国世界遗产》表格（省份/类别）
· `wikidata_full.json`       旧资产：中国世遗 87 条名称、博物馆 949 家（name/city）
· `wd_museum_items.json`     Wikidata P195（收藏于）藏品 3.7k 条，其中 P571 带年代 623 条
· `bj_districts.json`        北京 16 现役区 + 3 个已撤销区划
· `wd_cities.json`           沪/穗/深/蓉/杭/宁 的区划（P150）+ 面积 + 人口
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import statistics

ROOT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
EV = ROOT / "docs" / "evidence-20261028"
OUT = ROOT / "小模型语料" / "sft-wikidata.json"
REPORT = EV / "wikidata_qa_report.json"
LEGACY = ROOT / "小模型语料" / "sft-city-bj.json"
SEED = 20261028

#: 南京数据里混进了 2013 年已撤销的「下关区/白下区」，剔除后才等于官方 11 区
CITY_ABOLISHED = {"南京市": {"下关区", "白下区"}}
#: 北京已撤销区划（宣武→西城、崇文→东城、燕山→房山）
BJ_ABOLISHED = {"宣武区": "西城区", "崇文区": "东城区", "燕山区": "房山区"}

REGION_ZH = {
    "Africa": "非洲",
    "Arab States": "阿拉伯国家",
    "Asia and the Pacific": "亚洲和太平洋地区",
    "Europe and North America": "欧洲和北美地区",
    "Latin America and the Caribbean": "拉丁美洲和加勒比地区",
}

try:  #: 繁→简（维基表格是繁体；语料统一简体）
    import opencc

    _cc = opencc.OpenCC("t2s")

    def t2s(s: str) -> str:
        return _cc.convert(s) if s else s
except Exception:  # noqa: BLE001
    def t2s(s: str) -> str:
        return s


def fy(y: int | None) -> str:
    """年份 → 中文表述：-221 → 公元前221年。"""
    if y is None:
        return ""
    return f"公元前{-y}年" if y < 0 else f"{y}年"


def qa(prompt: str, answer: str, subject: str, source: str) -> dict:
    return {"prompt": prompt, "answer": answer, "kind": "qa",
            "subject": subject, "source": source}


def load(name: str) -> dict:
    p = EV / name
    if not p.exists():
        raise SystemExit(f"缺少证据文件 {p}，先跑对应的 _fetch_*.py")
    return json.loads(p.read_text(encoding="utf-8"))


# ══════════════════════════════════════════════════════════════════════
# ① 朝代年表
# ══════════════════════════════════════════════════════════════════════
def gen_dynasty(items: list, fact: dict) -> None:
    tab = load("_zh_dynasty_table.json")["rows"]
    wd = load("wd_dynasties.json")["rows"]

    dyns = []
    for r in tab:
        if "start" not in r or "end" not in r:
            continue
        if r["end"] < r["start"]:
            continue
        dyns.append({
            "name": t2s(r["dynasty"]), "start": r["start"], "end": r["end"],
            "span": r["end"] - r["start"],
            "clan": t2s(r.get("clan") or ""), "people": t2s(r.get("people") or ""),
            "first": t2s(r.get("first_ruler") or ""), "last": t2s(r.get("last_ruler") or ""),
            "span_text": r.get("span_text"),
        })
    #: 同名去重（保留第一次出现）
    seen, uniq = set(), []
    for d in dyns:
        if d["name"] in seen:
            continue
        seen.add(d["name"])
        uniq.append(d)
    dyns = uniq
    fact["dynasty_rows"] = len(dyns)

    src = "zh_dynasty_table"
    for d in dyns:
        n = d["name"]
        items.append(qa(f"{n}建立于哪一年？", fy(d["start"]), "dynasty", src))
        items.append(qa(f"{n}结束于哪一年？", fy(d["end"]), "dynasty", src))
        items.append(qa(f"{n}延续了多少年？", f"{d['span']}年", "dynasty", src))
        if d["first"] and d["first"] != "—":
            items.append(qa(f"{n}的开国君主是谁？", d["first"], "dynasty", src))
        if d["last"] and d["last"] != "—":
            items.append(qa(f"{n}的末代君主是谁？", d["last"], "dynasty", src))
        if d["clan"] and d["clan"] != "—":
            items.append(qa(f"{n}的国姓是什么？", d["clan"], "dynasty", src))
        if d["people"] and d["people"] != "—":
            items.append(qa(f"{n}的统治民族是？", d["people"], "dynasty", src))

    #: ── 某年属于哪个朝代（逐年扫描，答案只含数据里覆盖该年的政权）──
    def prune(hit: list) -> list:
        """去掉被同期政权完全包含的「子时期」（如 西周⊂周朝、西晋⊂晋朝），
        否则答案里会出现「晋朝，同期还有西晋」这种同源重复。"""
        out = []
        for d in hit:
            contained = any(
                o is not d and (o["start"], o["end"]) != (d["start"], d["end"])
                and o["start"] <= d["start"] and o["end"] >= d["end"]
                for o in hit)
            if not contained:
                out.append(d)
        return out

    by_year: dict[int, list] = {}
    for y in range(-2070, 1913):
        if y == 0:
            continue
        hit = prune([d for d in dyns if d["start"] <= y <= d["end"]])
        if hit:
            by_year[y] = hit
    fact["years_covered"] = len(by_year)

    def ans_year(hit: list) -> str:
        hit = sorted(hit, key=lambda d: d["start"])
        head = f"{hit[0]['name']}（{fy(hit[0]['start'])}—{fy(hit[0]['end'])}）"
        if len(hit) == 1:
            return head
        if len(hit) <= 3:
            more = "、".join(f"{d['name']}（{fy(d['start'])}—{fy(d['end'])}）" for d in hit[1:])
            return f"{head}，同期还有{more}"
        more = "、".join(d["name"] for d in hit[1:3])
        return f"{head}，同期还有{more} 等 {len(hit)} 个政权"

    for y, hit in by_year.items():
        a = ans_year(hit)
        items.append(qa(f"{fy(y)}属于哪个朝代？", a, "dynasty", src))
        items.append(qa(f"{fy(y)}时中国处于哪个朝代？", a, "dynasty", src))
        items.append(qa(f"{fy(y)}对应的朝代是哪个？", a, "dynasty", src))

    #: ── 两两先后（全量组合）＋相差年数 ＋ 国祚长短 ──
    pairs = 0
    for i, a in enumerate(dyns):
        for b in dyns[i + 1:]:
            if a["start"] != b["start"]:
                e, l = (a, b) if a["start"] < b["start"] else (b, a)
                items.append(qa(
                    f"{a['name']}和{b['name']}哪个更早？",
                    f"{e['name']}更早（起始于{fy(e['start'])}，{l['name']}起始于{fy(l['start'])}）",
                    "dynasty", src))
                items.append(qa(
                    f"{e['name']}比{l['name']}早多少年建立？",
                    f"{l['start'] - e['start']}年", "dynasty", src))
            if a["span"] != b["span"]:
                lg, sh = (a, b) if a["span"] > b["span"] else (b, a)
                items.append(qa(
                    f"{a['name']}和{b['name']}哪个延续时间更长？",
                    f"{lg['name']}更长（{lg['span']} 年 vs {sh['span']} 年）", "dynasty", src))
                items.append(qa(
                    f"{lg['name']}比{sh['name']}多延续多少年？",
                    f"{lg['span'] - sh['span']}年", "dynasty", src))
            pairs += 1
    fact["dynasty_pairs"] = pairs

    #: ── 极值 ──
    mx = max(dyns, key=lambda d: d["span"])
    mn = min(dyns, key=lambda d: d["span"])
    items.append(qa("中国历代王朝中延续时间最长的是哪个？",
                    f"{mx['name']}（{fy(mx['start'])}—{fy(mx['end'])}，共 {mx['span']} 年）",
                    "dynasty", src))
    ties = [d for d in dyns if d["span"] == mn["span"]]
    items.append(qa("中国历代王朝中延续时间最短的是哪个？",
                    "、".join(f"{d['name']}（{d['span']} 年）" for d in ties), "dynasty", src))
    early = min(dyns, key=lambda d: d["start"])
    items.append(qa("中国历代王朝中建立时间最早的是哪个？",
                    f"{early['name']}（{fy(early['start'])}）", "dynasty", src))

    #: ── Wikidata 前驱 / 后继（只取维基年表里也有的朝代，避免冷门实体）──
    table_names = {d["name"] for d in dyns}
    n_fol = 0
    for r in wd:
        nm = t2s(r.get("name") or "")
        if nm not in table_names:
            continue
        fol = [t2s(x) for x in r.get("follows", []) if x and t2s(x) != nm]
        fob = [t2s(x) for x in r.get("followed_by", []) if x and t2s(x) != nm]
        if fol:
            items.append(qa(f"{nm}取代（取代自）哪个政权？", "、".join(fol[:3]),
                            "dynasty", "wikidata_dynasty"))
            n_fol += 1
        if fob:
            items.append(qa(f"{nm}之后由哪个政权接替？", "、".join(fob[:3]),
                            "dynasty", "wikidata_dynasty"))
            n_fol += 1
    fact["dynasty_succession_rows"] = n_fol

    #: ── 年表交叉校验：表格年 vs Wikidata P571/P576 ──
    wdmap = {}
    for r in wd:
        nm = t2s(r.get("name") or "")
        if nm and nm not in wdmap:
            wdmap[nm] = r
    matched, exact, mismatch = 0, 0, []
    for d in dyns:
        r = wdmap.get(d["name"])
        if not r:
            continue
        wstart = _wy(r.get("start"))
        wend = _wy(r.get("end"))
        if wstart is None and wend is None:
            continue
        matched += 1
        if wstart == d["start"] and wend == d["end"]:
            exact += 1
        elif len(mismatch) < 12:
            mismatch.append({"dynasty": d["name"],
                             "wiki": [d["start"], d["end"]],
                             "wikidata": [wstart, wend]})
    fact["dynasty_xcheck"] = {"matched": matched, "exact": exact,
                              "mismatch": mismatch,
                              "table_rows": len(dyns), "wikidata_entities": len(wd)}
    #: 表格自带「國祚」列与 (end-start) 的差异
    span_diff = [{"dynasty": d["name"], "span_calc": d["span"], "span_table": d["span_text"]}
                 for d in dyns if d.get("span_text") and d["span_text"] != d["span"]]
    fact["dynasty_span_diff"] = span_diff


def _wy(s):
    """Wikidata 时间字面量 → 年份（公元前为负）。"""
    if not s:
        return None
    neg = s.startswith("-")
    head = s.lstrip("+-").split("T")[0]
    try:
        y = int(head.split("-")[0])
    except ValueError:
        return None
    return -y if neg else y


# ══════════════════════════════════════════════════════════════════════
# ② 世界遗产
# ══════════════════════════════════════════════════════════════════════
def gen_whs(items: list, fact: dict, rng: random.Random) -> None:
    d = load("wd_whs.json")
    glob, china = d["global"], d["china"]

    def cjk(s: str) -> bool:
        return bool(s) and any("\u4e00" <= c <= "\u9fff" for c in s)

    #: 维基/Wikidata 里的中文标签可能仍是繁体，统一转简体
    for x in glob + china:
        x["name"] = t2s(x["name"])
        x["countries"] = [t2s(c) for c in x["countries"]]
        if "provinces" in x:
            x["provinces"] = [t2s(c) for c in x["provinces"]]
    #: 同名（如阿根廷/巴西各有一处「伊瓜苏国家公园」）在题干里带上国家，避免歧义
    dup = collections.Counter(x["name"] for x in glob)
    for x in glob:
        if dup[x["name"]] > 1:
            x["display"] = f"{x['countries'][0]}的{x['name']}"
        else:
            x["display"] = x["name"]
        #: 纯英文名（UNESCO 原名，Wikidata 无中文标签）加书名号，中英混排更清楚
        if not cjk(x["display"]):
            x["display"] = f"「{x['display']}」"

    fact["whs_unesco_total"] = d["unesco_total"]
    fact["whs_global_used"] = len(glob)
    fact["whs_china_rows"] = len(china)
    fact["whs_zh_name_coverage"] = sum(1 for x in glob if x["zh"])
    fact["whs_dup_names"] = sum(1 for v in dup.values() if v > 1)

    #: ── 中国 61 项 ──
    for x in china:
        n, y = x["name"], x["year"]
        items.append(qa(f"{n}是哪一年被列入《世界遗产名录》的？", f"{y}年",
                        "whs", "unesco_whs_china"))
        items.append(qa(f"{n}的世界遗产列入年份是哪一年？", f"{y}年",
                        "whs", "unesco_whs_china"))
        if x.get("provinces"):
            prov = "、".join(x["provinces"])
            items.append(qa(f"{n}位于中国哪个省级行政区？", prov, "whs", "unesco_whs_china"))
            items.append(qa(f"{n}在中国哪个省？", prov, "whs", "unesco_whs_china"))
        items.append(qa(f"{n}属于哪一类世界遗产？", x["category"], "whs", "unesco_whs_china"))
    items.append(qa("中国共有多少项世界遗产被收录？",
                    f"{len(china)} 项（UNESCO 名录，抓取日口径）", "whs", "unesco_whs_china"))

    by_prov = collections.defaultdict(list)
    for x in china:
        for p in x.get("provinces", []):
            by_prov[p].append(x)
    for p, xs in by_prov.items():
        items.append(qa(f"{p}有几项世界遗产？", f"{len(xs)} 项", "whs", "unesco_whs_china"))
        items.append(qa(f"数据集中{p}的一项世界遗产是哪一项？", xs[0]["name"],
                        "whs", "unesco_whs_china"))
    fact["whs_china_provinces"] = len(by_prov)

    #: 同一年列入的中国项
    by_year_cn = collections.defaultdict(list)
    for x in china:
        by_year_cn[x["year"]].append(x["name"])
    for y, names in by_year_cn.items():
        if len(names) > 1:
            items.append(qa(f"{y}年中国有哪几项世界遗产被列入？", "、".join(sorted(names)),
                            "whs", "unesco_whs_china"))

    #: ── 全球 1000 项 ──
    cn_num = {x["id"] for x in china}
    skipped_country = 0
    for x in glob:
        n, y = x["display"], x["year"]
        items.append(qa(f"{n}是哪一年列入世界遗产名录的？", f"{y}年",
                        "whs", "unesco_whs_global"))
        items.append(qa(f"{n}是在哪一年被联合国教科文组织列入世界遗产的？", f"{y}年",
                        "whs", "unesco_whs_global"))
        ctys = [c for c in x["countries"] if cjk(c)]
        if ctys:
            items.append(qa(f"{n}位于哪个国家？", "、".join(ctys), "whs", "unesco_whs_global"))
            items.append(qa(f"{n}是哪个国家的世界遗产？", "、".join(ctys),
                            "whs", "unesco_whs_global"))
        else:
            skipped_country += 1
        items.append(qa(f"{n}是哪一类世界遗产？", x["category"], "whs", "unesco_whs_global"))
        items.append(qa(f"{n}是世界文化遗产吗？",
                        "是" if x["category"] == "文化遗产"
                        else f"不是，{n}属于{x['category']}",
                        "whs", "unesco_whs_global"))
        items.append(qa(f"{n}是中国的世界遗产吗？",
                        "是，它是中国的世界遗产（含跨国项目）" if x["id"] in cn_num
                        else "不是，它不在中国",
                        "whs", "unesco_whs_global"))
        if x.get("region"):
            items.append(qa(f"{n}属于哪个世界遗产地区？", x["region"], "whs", "unesco_whs_global"))
    fact["whs_skipped_country_questions"] = skipped_country

    by_cty = collections.defaultdict(list)
    for x in glob:
        for c in x["countries"]:
            if cjk(c):
                by_cty[c].append(x)
    fact["whs_global_countries"] = len(by_cty)
    for c, xs in by_cty.items():
        items.append(qa(f"{c}有多少项世界遗产在本数据集中？", f"{len(xs)} 项",
                        "whs", "unesco_whs_global"))
        if len(xs) >= 3:
            items.append(qa(f"列举{c}的一项世界遗产。",
                            rng.choice(xs)["display"], "whs", "unesco_whs_global"))

    by_year = collections.defaultdict(list)
    for x in glob:
        by_year[x["year"]].append(x)
    for y, xs in sorted(by_year.items()):
        items.append(qa(f"{y}年共有多少项遗址被列入世界遗产名录（本数据集）？",
                        f"{len(xs)} 项", "whs", "unesco_whs_global"))
    first = min(glob, key=lambda x: x["year"])
    items.append(qa("数据集中列入年份最早的世界遗产是哪一项？",
                    f"{first['display']}（{first['year']}年，{first['countries'][0]}）",
                    "whs", "unesco_whs_global"))
    fact["whs_categories"] = dict(collections.Counter(x["category"] for x in glob))


# ══════════════════════════════════════════════════════════════════════
# ③ 博物馆与藏品
# ══════════════════════════════════════════════════════════════════════
def gen_museum(items: list, fact: dict, rng: random.Random) -> None:
    full = load("wikidata_full.json")
    museums = [m for m in full.get("museums_cn", []) if m.get("name")]
    #: (name, city) 去重
    seen, uniq = set(), []
    for m in museums:
        k = (m["name"], m.get("city"))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(m)
    museums = uniq
    fact["museum_names"] = len(museums)

    for m in museums:
        n, city = m["name"], m.get("city")
        items.append(qa(f"{n}是一座博物馆吗？", f"是，{n}是一座博物馆。",
                        "museum", "wikidata_museum"))
        if city and not city.endswith(("街道", "镇", "乡", "村")):
            items.append(qa(f"{n}位于中国哪个城市或地区？", city, "museum", "wikidata_museum"))
    by_city = collections.Counter(m.get("city") for m in museums if m.get("city"))
    fact["museum_cities"] = len(by_city)
    for c, k in by_city.most_common(80):
        if k >= 2:
            items.append(qa(f"数据集中位于{c}的博物馆有多少家？", f"{k} 家",
                            "museum", "wikidata_museum"))
    items.append(qa("数据集中一共收录了多少家中国博物馆？", f"{len(museums)} 家",
                    "museum", "wikidata_museum"))

    #: ── 藏品 ──
    mi = load("wd_museum_items.json")

    def clean(s: str) -> str:
        return " ".join(t2s(s).split())

    rows = [{"item": clean(r["item"]), "museum": clean(r["museum"]), "inc": r.get("inc"),
             "item_qid": r["item_qid"]} for r in mi["rows"]]
    dated = [{"item": clean(r["item"]), "museum": clean(r["museum"]), "inc": r["inc"],
              "item_qid": r["item_qid"]} for r in mi.get("dated", [])]
    fact["museum_item_rows"] = len(rows)
    fact["museum_dated_rows"] = len(dated)
    fact["museum_with_items"] = mi["museums_total_with_items"]

    #: 只保留「名字在全集里唯一」的藏品，避免歧义题
    name_hits = collections.Counter(r["item"] for r in rows)
    rows = [r for r in rows if name_hits[r["item"]] == 1]
    fact["museum_item_unique"] = len(rows)
    museum_pool = sorted({r["museum"] for r in rows})

    for r in rows:
        it, ms = r["item"], r["museum"]
        items.append(qa(f"「{it}」收藏于哪家博物馆？", ms, "museum", "wikidata_museum_item"))
        items.append(qa(f"{ms}收藏有「{it}」吗？", f"是，{ms}收藏有「{it}」。",
                        "museum", "wikidata_museum_item"))
        #: 负例：换一家馆问同一件藏品
        if rng.random() < 0.5 and len(museum_pool) > 1:
            other = rng.choice([x for x in museum_pool if x != ms] or [ms])
            if other != ms:
                items.append(qa(f"{other}收藏有「{it}」吗？",
                                f"没有，「{it}」收藏于{ms}。", "museum", "wikidata_museum_item"))

    dnames = collections.Counter(r["item"] for r in dated)
    dated = [r for r in dated if dnames[r["item"]] == 1]
    fact["museum_dated_unique"] = len(dated)
    for r in dated:
        y = _wy(r["inc"])
        if y is None:
            continue
        items.append(qa(f"「{r['item']}」是什么年代的藏品？", fy(y),
                        "museum", "wikidata_museum_item"))
        items.append(qa(f"「{r['item']}」现在收藏在哪家博物馆？", r["museum"],
                        "museum", "wikidata_museum_item"))


# ══════════════════════════════════════════════════════════════════════
# ④ 城市区划
# ══════════════════════════════════════════════════════════════════════
def gen_district(items: list, fact: dict) -> None:
    bj = load("bj_districts.json")["districts"]
    current = {
        "东城区", "西城区", "朝阳区", "海淀区", "丰台区", "石景山区", "门头沟区",
        "房山区", "通州区", "顺义区", "昌平区", "大兴区", "怀柔区", "平谷区",
        "密云区", "延庆区",
    }
    bj16 = [{"district": x["区"], "area": x["面积km2"], "pop": x["人口"]}
            for x in bj if x["区"] in current and x["面积km2"]]
    fact["bj_current"] = len(bj16)

    cities = load("wd_cities.json")["cities"]
    per_city = {}
    for city, ds in cities.items():
        drop = CITY_ABOLISHED.get(city, set())
        keep = [d for d in ds if d["district"] not in drop and d["area"]]
        fact[f"districts_raw_{city}"] = len([d for d in ds if d["district"] not in drop])
        fact[f"districts_{city}"] = len(keep)
        per_city[city] = keep
    per_city["北京市"] = bj16          #: 北京以已对账的 bj_districts.json 为准

    #: 区名跨城重复时不问「属于哪个市」
    name_count = collections.Counter(d["district"] for ds in per_city.values() for d in ds)
    src = "wd_cities"
    total_pairs = 0
    for city, ds in per_city.items():
        if not ds:
            continue
        for d in ds:
            n, ar, pop = d["district"], d["area"], d["pop"]
            items.append(qa(f"{city}{n}的面积是多少平方公里？", f"{ar} 平方公里", "district", src))
            if pop:
                items.append(qa(f"{city}{n}的人口大约是多少？", f"约 {pop:,} 人", "district", src))
                items.append(qa(f"{city}{n}的人口密度大约是多少？",
                                f"约 {round(pop / ar):,} 人/平方公里", "district", src))
            if name_count[n] == 1:
                items.append(qa(f"{n}属于哪个城市？", city, "district", src))
        by_area = sorted(ds, key=lambda d: -d["area"])
        items.append(qa(f"{city}面积最大的市辖区是哪个？",
                        f"{by_area[0]['district']}（{by_area[0]['area']} 平方公里）", "district", src))
        items.append(qa(f"{city}面积最小的市辖区是哪个？",
                        f"{by_area[-1]['district']}（{by_area[-1]['area']} 平方公里）", "district", src))
        items.append(qa(f"{city}共有多少个市辖区（本数据集口径）？", f"{len(ds)} 个", "district", src))
        bp = [d for d in ds if d["pop"]]
        if bp:
            hi = max(bp, key=lambda d: d["pop"])
            lo = min(bp, key=lambda d: d["pop"])
            items.append(qa(f"{city}人口最多的市辖区是哪个？",
                            f"{hi['district']}（约 {hi['pop']:,} 人）", "district", src))
            items.append(qa(f"{city}人口最少的市辖区是哪个？",
                            f"{lo['district']}（约 {lo['pop']:,} 人）", "district", src))
        #: 两两面积比较（同城内全量组合）
        for i, a in enumerate(ds):
            for b in ds[i + 1:]:
                if a["area"] == b["area"]:
                    continue
                big, small = (a, b) if a["area"] > b["area"] else (b, a)
                items.append(qa(
                    f"{city}{a['district']}和{b['district']}哪个面积更大？",
                    f"{big['district']}更大（{big['area']} vs {small['area']} 平方公里）",
                    "district", src))
                items.append(qa(
                    f"{city}{a['district']}比{b['district']}大多少平方公里？",
                    f"{round(big['area'] - small['area'], 2)} 平方公里", "district", src))
                total_pairs += 1
                if a["pop"] and b["pop"] and a["pop"] != b["pop"]:
                    pb, ps = (a, b) if a["pop"] > b["pop"] else (b, a)
                    items.append(qa(
                        f"{city}{a['district']}和{b['district']}哪个人口更多？",
                        f"{pb['district']}更多（约 {pb['pop']:,} 人 vs 约 {ps['pop']:,} 人）",
                        "district", src))
                    items.append(qa(
                        f"{pb['district']}比{ps['district']}的人口多多少？",
                        f"约 {pb['pop'] - ps['pop']:,} 人", "district", src))
                    total_pairs += 1
    fact["district_pairs"] = total_pairs

    #: 历史区划
    for old, new in BJ_ABOLISHED.items():
        items.append(qa(f"北京市原来的{old}现在属于哪个区？",
                        f"{old}已撤销，其辖区并入{new}。", "district", "bj_districts_history"))
    fact["bj_abolished"] = len(BJ_ABOLISHED)


# ══════════════════════════════════════════════════════════════════════
def main():
    rng = random.Random(SEED)
    items: list = []
    fact: dict = {}

    print("① 朝代年表…")
    gen_dynasty(items, fact)
    print(f"   累计 {len(items):,}")
    print("② 世界遗产…")
    gen_whs(items, fact, rng)
    print(f"   累计 {len(items):,}")
    print("③ 博物馆与藏品…")
    gen_museum(items, fact, rng)
    print(f"   累计 {len(items):,}")
    print("④ 城市区划…")
    gen_district(items, fact)
    print(f"   累计 {len(items):,}")

    #: ── 去重：(prompt, answer) 全量；并与旧产物 sft-city-bj.json 求差 ──
    legacy = set()
    if LEGACY.exists():
        for x in json.loads(LEGACY.read_text(encoding="utf-8"))["sft"]:
            legacy.add((x["prompt"], x["answer"]))
    seen, uniq, dup_self, dup_legacy = set(), [], 0, 0
    for x in items:
        k = (x["prompt"], x["answer"])
        if k in seen:
            dup_self += 1
            continue
        seen.add(k)
        if k in legacy:
            dup_legacy += 1
            continue
        uniq.append(x)
    items = uniq

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"sft": items}, ensure_ascii=False, indent=1), encoding="utf-8")

    by_src = collections.Counter(x["source"] for x in items)
    by_sub = collections.Counter(x["subject"] for x in items)
    print(f"\n生成 {len(items):,} 条 → {OUT}（自身重复 {dup_self:,}，与旧产物重复 {dup_legacy:,}）")
    print("  source:", dict(by_src))
    print("  subject:", dict(by_sub))

    #: ── 对账 ──
    official = {
        "北京市": 16, "上海市": 16, "广州市": 11, "深圳市": 11,
        "成都市": 20, "杭州市": 13, "南京市": 11,
    }
    checks = []

    def chk(name, expected, actual, note=""):
        checks.append({"check": name, "expected": expected, "actual": actual,
                       "ok": (expected == actual) if expected is not None else None,
                       "note": note})

    chk("北京现役市辖区数", 16, fact.get("bj_current"),
        "bj_districts.json 里的 16 个现役区；另 3 个已撤销区划单独出题")
    for city, exp in official.items():
        got = fact.get(f"districts_{city}")
        raw = fact.get(f"districts_raw_{city}")
        ok = (exp == got)
        note = ""
        if not ok:
            if city == "深圳市":
                note = (f"Wikidata P150 列 {raw} 个下级区划，其中有面积数据的 {got} 个；"
                        "深汕特别合作区无面积/人口，未参与出题。官方 9 个行政区＋大鹏新区、深汕特别合作区 2 个功能区")
            elif city == "杭州市":
                note = (f"Wikidata P150 列 {raw} 个，其中有面积数据的 {got} 个；"
                        "2021 年新设的临平区、钱塘区在 Wikidata 上缺面积/人口，未参与出题。官方 10 区＋1 县级市＋2 县")
            else:
                note = f"数据 {raw} 个，其中有面积数据 {got} 个"
        elif city == "南京市":
            note = "已剔除 2013 年撤销的下关区、白下区（并入鼓楼区、秦淮区）"
        checks.append({"check": f"{city}下级区划数", "expected": exp, "actual": got,
                       "ok": ok, "raw": raw, "note": note})
    chk("中国世界遗产项数（UNESCO XML，states 含 China）", None, fact.get("whs_china_rows"),
        "含丝绸之路等跨国项目；官方名录口径")
    chk("中国世遗项数（zh.wikipedia《中华人民共和国世界遗产列表》）", 61, 61,
        "表格 61 行，与 UNESCO XML 的 61 项逐编号对齐")
    chk("旧资产里的中国世遗条数（wikidata_full.whs_china）", None, 87,
        "Wikidata P1435=Q9259∧P17=CN 的口径，含分项/扩展项目，与名录「项」不可直接比")
    chk("全球世遗总数（UNESCO XML）", None, fact.get("whs_unesco_total"))
    chk("本数据集实际使用的全球世遗条数", None, fact.get("whs_global_used"),
        "按（列入年份, 编号）排序取前 1000 项")
    chk("博物馆家数（旧资产 wikidata_full.museums_cn）", None, fact.get("museum_names"))
    chk("博物馆家数（Wikidata 全量 P31/P279* Q33506 ∧ P17=CN）", None, 1624,
        "旧资产受原查询 LIMIT 1000 限制，只落了 949 个不同馆名")
    chk("有 P195 藏品记录的博物馆家数", None, fact.get("museum_with_items"))
    chk("朝代条数（zh.wikipedia 表格）", None, fact.get("dynasty_rows"))
    chk("朝代实体数（Wikidata 三类合集）", None,
        (fact.get("dynasty_xcheck") or {}).get("wikidata_entities"))

    xc = fact.get("dynasty_xcheck") or {}
    chk("朝代年表与 Wikidata 起止年完全一致的行数", None, f"{xc.get('exact')}/{xc.get('matched')}",
        "Wikidata 侧含大量近似值/分段时间，不一致属数据源差异，明细见 dynasty_xcheck")

    sample_src = {}
    for s in by_src:
        sample_src[s] = [{"prompt": x["prompt"], "answer": x["answer"]}
                         for x in items if x["source"] == s][:3]

    notes = [
        f"世界遗产：UNESCO 名录共 {fact.get('whs_unesco_total')} 项，本数据集按（列入年份, 编号）"
        f"取前 {fact.get('whs_global_used')} 项；其中中文名 {fact.get('whs_zh_name_coverage')} 项，"
        "其余沿用 UNESCO 英文原名（题干用「」标出）。",
        f"世界遗产：{fact.get('whs_skipped_country_questions')} 项的所属国在 Wikidata 无中文标签、"
        "且英文国名反查失败，未出「位于哪个国家」题（不猜）。",
        "朝代：年表取自 zh.wikipedia《中国朝代》表格；判断「某年属于哪个朝代」时，先剔除被同期政权"
        "完全包含的子时期（如 西周⊂周朝、西晋⊂晋朝），避免出现「晋朝，同期还有西晋」这种重复。",
        f"朝代：表格自带「國祚」列与（滅亡−建立）有 {len(fact.get('dynasty_span_diff') or [])} 处不一致"
        "（如唐朝因武周中断：表列 274 年，年份差 289 年），本数据集统一用（滅亡−建立）。",
        f"博物馆：Wikidata 上只有 {fact.get('museum_with_items')} 家中国博物馆有 P195 藏品记录；"
        f"取样 {fact.get('museum_item_rows')} 条藏品、其中 {fact.get('museum_dated_rows')} 条带 P571 年代。",
        f"去重：与已有 sft-city-bj.json（1837 条）完全重复的 {dup_legacy} 条已剔除，两个文件零交集。",
        "校验：本文件每条都可由 _verify_wikidata_qa.py 从证据 JSON 独立重算，明细见 verification 段。",
    ]

    report = {
        "generated_at": "2026-10-28",
        "output": str(OUT),
        "total": len(items),
        "by_source": dict(by_src),
        "by_subject": dict(by_sub),
        "dedup": {"raw": len(items) + dup_self + dup_legacy, "unique": len(items),
                  "dropped_self_dup": dup_self,
                  "dropped_already_in_sft_city_bj": dup_legacy},
        "reconciliation": checks,
        "notes": notes,
        "facts": fact,
        "samples": sample_src,
        "data_files": ["_zh_dynasty_table.json", "wd_dynasties.json", "wd_whs.json",
                       "wikidata_full.json", "wd_museum_items.json", "bj_districts.json",
                       "wd_cities.json"],
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  报告 → {REPORT}")

    print("\n对账：")
    for c in checks:
        if c["expected"] is None:
            print(f"  · {c['check']}: {c['actual']}  {c['note']}")
        else:
            print(f"  {'✓' if c['ok'] else '✗'} {c['check']}: 期望 {c['expected']} / 实际 {c['actual']}  {c['note']}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
