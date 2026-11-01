"""独立校验 `sft-wikidata.json`：把每条 QA 的答案**重新从证据文件推一遍**。

校验器不 import 生成器，只读证据 JSON + 产物，按题干正则反查事实：
命中即重算答案并与产物比对，不命中则计入 unmatched（用于发现模板漏覆盖）。
结果合并写进 `wikidata_qa_report.json` 的 `verification` 段。
"""
from __future__ import annotations

import collections
import json
import pathlib
import re

ROOT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
EV = ROOT / "docs" / "evidence-20261028"
SFT = ROOT / "小模型语料" / "sft-wikidata.json"
REPORT = EV / "wikidata_qa_report.json"

CITY_DROP = {"南京市": {"下关区", "白下区"}}
BJ_ABOLISHED = {"宣武区": "西城区", "崇文区": "东城区", "燕山区": "房山区"}
REGION_ZH = {"Africa": "非洲", "Arab States": "阿拉伯国家",
             "Asia and the Pacific": "亚洲和太平洋地区",
             "Europe and North America": "欧洲和北美地区",
             "Latin America and the Caribbean": "拉丁美洲和加勒比地区"}

try:
    import opencc
    _cc = opencc.OpenCC("t2s")

    def t2s(s):
        return _cc.convert(s) if s else s
except Exception:  # noqa: BLE001
    def t2s(s):
        return s


def fy(y):
    if y is None:
        return ""
    return f"公元前{-y}年" if y < 0 else f"{y}年"


def yv(s):
    """'公元前597年' / '1332年' → 整数。"""
    if not s:
        return None
    m = re.match(r"公元前(\d+)年", s)
    if m:
        return -int(m.group(1))
    m = re.match(r"(\d+)年", s)
    return int(m.group(1)) if m else None


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


class V:
    def __init__(self):
        self.fam = collections.Counter()
        self.ok = collections.Counter()
        self.bad = []
        self.unmatched = collections.Counter()
        self.examples = collections.defaultdict(list)
        self.unmatched_ex = collections.defaultdict(list)

    def check(self, fam, prompt, expected, got):
        self.fam[fam] += 1
        if str(expected) == str(got):
            self.ok[fam] += 1
        elif len(self.bad) < 40:
            self.bad.append({"family": fam, "prompt": prompt,
                             "expected": str(expected), "got": str(got)})

    def miss(self, prompt):
        #: 未覆盖的题干按前缀归类，方便看漏了哪类模板
        k = re.sub(r"[0-9]+", "N", prompt)[:14]
        self.unmatched[k] += 1
        if len(self.unmatched_ex[k]) < 3:
            self.unmatched_ex[k].append(prompt)


def build():
    db = {}
    #: 朝代
    tab = load(EV / "_zh_dynasty_table.json")["rows"]
    dyn = {}
    for r in tab:
        if "start" not in r or "end" not in r:
            continue
        n = t2s(r["dynasty"])
        dyn.setdefault(n, {"start": r["start"], "end": r["end"],
                           "span": r["end"] - r["start"],
                           "first": t2s(r.get("first_ruler") or ""),
                           "last": t2s(r.get("last_ruler") or ""),
                           "clan": t2s(r.get("clan") or ""),
                           "people": t2s(r.get("people") or "")})
    db["dyn"] = dyn
    db["dyn_ordered"] = list(dyn.items())

    #: 世遗
    w = load(EV / "wd_whs.json")
    whs = {}
    for x in w["global"] + w["china"]:
        nm = t2s(x["name"])
        ctys = [t2s(c) for c in x["countries"]]
        rec = {"year": x["year"], "category": x["category"],
               "countries": ctys, "region": x.get("region") or "",
               "provinces": [t2s(p) for p in x.get("provinces", [])],
               "id": x["id"], "name": nm}
        whs.setdefault(nm, rec)
    dup = collections.Counter(t2s(x["name"]) for x in w["global"])
    for x in w["global"]:
        nm = t2s(x["name"])
        rec = {"year": x["year"], "category": x["category"],
               "countries": [t2s(c) for c in x["countries"]],
               "region": x.get("region") or "",
               "provinces": [t2s(p) for p in x.get("provinces", [])],
               "id": x["id"], "name": nm}
        if dup[nm] > 1:
            whs[f"{t2s(x['countries'][0])}的{nm}"] = rec
        if not any("\u4e00" <= c <= "\u9fff" for c in nm):
            whs[f"「{nm}」"] = rec
    db["whs"] = whs
    db["whs_global"] = w["global"]
    db["whs_china"] = w["china"]
    db["whs_dup"] = collections.Counter(t2s(x["name"]) for x in w["global"])
    db["wd_dyn"] = load(EV / "wd_dynasties.json")["rows"]

    #: 博物馆
    full = load(EV / "wikidata_full.json")
    db["museum"] = {}
    for m in full["museums_cn"]:
        if m.get("name"):
            db["museum"].setdefault(m["name"], m.get("city"))
    mi = load(EV / "wd_museum_items.json")

    def clean(s):
        return " ".join(t2s(s).split())

    db["item2museum"] = {}
    for r in list(mi["rows"]) + list(mi.get("dated", [])):
        db["item2museum"].setdefault(clean(r["item"]), set()).add(clean(r["museum"]))
    db["dated"] = {}
    for r in mi.get("dated", []):
        db["dated"].setdefault(clean(r["item"]), r["inc"])
    db["museum_item_raw"] = [{"item": clean(r["item"]), "museum": clean(r["museum"])}
                             for r in mi["rows"]]

    #: 区划
    dist = {}
    bj = load(EV / "bj_districts.json")["districts"]
    for x in bj:
        if x["区"] in {"东城区", "西城区", "朝阳区", "海淀区", "丰台区", "石景山区",
                       "门头沟区", "房山区", "通州区", "顺义区", "昌平区", "大兴区",
                       "怀柔区", "平谷区", "密云区", "延庆区"}:
            dist[x["区"]] = {"city": "北京市", "area": x["面积km2"], "pop": x["人口"]}
    cities = load(EV / "wd_cities.json")["cities"]
    for city, ds in cities.items():
        if city == "北京市":
            continue
        for d in ds:
            if d["district"] in CITY_DROP.get(city, set()) or not d["area"]:
                continue
            dist[d["district"]] = {"city": city, "area": d["area"], "pop": d["pop"]}
    db["dist"] = dist
    for name, rec in dist.items():
        rec["district"] = name
    db["city_districts"] = collections.defaultdict(list)
    for n, v in dist.items():
        db["city_districts"][v["city"]].append({"district": n, **v})
    return db


def main():
    db = build()
    items = load(SFT)["sft"]
    v = V()
    dyn, whs, dist = db["dyn"], db["whs"], db["dist"]

    #: ── 朝代 ──
    p_year = re.compile(r"^(.+?)属于哪个朝代？$")
    p_year2 = re.compile(r"^(.+?)时中国处于哪个朝代？$")
    p_year3 = re.compile(r"^(.+?)对应的朝代是哪个？$")
    for x in items:
        q, a = x["prompt"], x["answer"]
        m = re.match(r"^(.+?)建立于哪一年？$", q)
        if m and m.group(1) in dyn:
            v.check("dyn_start", q, fy(dyn[m.group(1)]["start"]), a)
            continue
        m = re.match(r"^(.+?)结束于哪一年？$", q)
        if m and m.group(1) in dyn:
            v.check("dyn_end", q, fy(dyn[m.group(1)]["end"]), a)
            continue
        m = re.match(r"^(.+?)延续了多少年？$", q)
        if m and m.group(1) in dyn:
            v.check("dyn_span", q, f"{dyn[m.group(1)]['span']}年", a)
            continue
        m = re.match(r"^(.+?)的开国君主是谁？$", q)
        if m and m.group(1) in dyn:
            v.check("dyn_first", q, dyn[m.group(1)]["first"], a)
            continue
        m = re.match(r"^(.+?)的末代君主是谁？$", q)
        if m and m.group(1) in dyn:
            v.check("dyn_last", q, dyn[m.group(1)]["last"], a)
            continue
        m = re.match(r"^(.+?)的国姓是什么？$", q)
        if m and m.group(1) in dyn:
            v.check("dyn_clan", q, dyn[m.group(1)]["clan"], a)
            continue
        m = re.match(r"^(.+?)的统治民族是？$", q)
        if m and m.group(1) in dyn:
            v.check("dyn_people", q, dyn[m.group(1)]["people"], a)
            continue
        m = p_year.match(q) or p_year2.match(q) or p_year3.match(q)
        if m:
            y = yv(m.group(1))
            lead = a.split("（")[0]
            d = dyn.get(lead)
            if y is None or d is None:
                v.check("dyn_year", q, "无法解析", a)
            else:
                v.check("dyn_year", q, "在范围内" if d["start"] <= y <= d["end"] else "越界", "在范围内")
            continue
        m = re.match(r"^(.+?)和(.+?)哪个更早？$", q)
        if m and m.group(1) in dyn and m.group(2) in dyn:
            e = m.group(1) if dyn[m.group(1)]["start"] < dyn[m.group(2)]["start"] else m.group(2)
            v.check("dyn_earlier", q, a.startswith(e), True)
            continue
        m = re.match(r"^(.+?)比(.+?)早多少年建立？$", q)
        if m and m.group(1) in dyn and m.group(2) in dyn:
            diff = dyn[m.group(2)]["start"] - dyn[m.group(1)]["start"]
            v.check("dyn_earlier_diff", q, f"{diff}年", a)
            continue
        m = re.match(r"^(.+?)和(.+?)哪个延续时间更长？$", q)
        if m and m.group(1) in dyn and m.group(2) in dyn:
            lg = m.group(1) if dyn[m.group(1)]["span"] > dyn[m.group(2)]["span"] else m.group(2)
            v.check("dyn_span_cmp", q, a.startswith(lg), True)
            continue
        m = re.match(r"^(.+?)比(.+?)多延续多少年？$", q)
        if m and m.group(1) in dyn and m.group(2) in dyn:
            diff = dyn[m.group(1)]["span"] - dyn[m.group(2)]["span"]
            v.check("dyn_span_diff", q, f"{diff}年", a)
            continue

        #: ── 世遗 ──
        m = re.match(r"^(.+?)(是哪一年被列入《世界遗产名录》的？|的世界遗产列入年份是哪一年？|"
                     r"是哪一年列入世界遗产名录的？|是在哪一年被联合国教科文组织列入世界遗产的？)$", q)
        if m and m.group(1) in whs:
            v.check("whs_year", q, f"{whs[m.group(1)]['year']}年", a)
            continue
        m = re.match(r"^(.+?)(位于中国哪个省级行政区？|在中国哪个省？)$", q)
        if m and m.group(1) in whs:
            v.check("whs_province", q, "、".join(whs[m.group(1)]["provinces"]), a)
            continue
        m = re.match(r"^(.+?)(属于哪一类世界遗产？|是哪一类世界遗产？)$", q)
        if m and m.group(1) in whs:
            v.check("whs_category", q, whs[m.group(1)]["category"], a)
            continue
        m = re.match(r"^(.+?)(位于哪个国家？|是哪个国家的世界遗产？)$", q)
        if m and m.group(1) in whs:
            ctys = [c for c in whs[m.group(1)]["countries"]
                    if any("\u4e00" <= ch <= "\u9fff" for ch in c)]
            v.check("whs_country", q, "、".join(ctys), a)
            continue
        m = re.match(r"^(.+?)是世界文化遗产吗？$", q)
        if m and m.group(1) in whs:
            exp = "是" if whs[m.group(1)]["category"] == "文化遗产" else \
                  f"不是，{m.group(1)}属于{whs[m.group(1)]['category']}"
            v.check("whs_is_cultural", q, exp, a)
            continue
        m = re.match(r"^(.+?)是中国的世界遗产吗？$", q)
        if m and m.group(1) in whs:
            exp = "是，它是中国的世界遗产（含跨国项目）" if any(
                c in ("中华人民共和国", "中国") for c in whs[m.group(1)]["countries"]) \
                else "不是，它不在中国"
            v.check("whs_is_china", q, exp, a)
            continue
        m = re.match(r"^(.+?)属于哪个世界遗产地区？$", q)
        if m and m.group(1) in whs:
            v.check("whs_region", q, whs[m.group(1)]["region"], a)
            continue

        #: ── 博物馆 ──
        m = re.match(r"^(.+?)是一座博物馆吗？$", q)
        if m:
            v.check("museum_is", q, "是，%s是一座博物馆。" % m.group(1)
                    if m.group(1) in db["museum"] else "不在列表", a)
            continue
        m = re.match(r"^(.+?)位于中国哪个城市或地区？$", q)
        if m and m.group(1) in db["museum"]:
            v.check("museum_city", q, db["museum"][m.group(1)], a)
            continue
        m = re.match(r"^数据集中位于(.+?)的博物馆有多少家？$", q)
        if m:
            n = sum(1 for c in db["museum"].values() if c == m.group(1))
            v.check("museum_city_count", q, f"{n} 家", a)
            continue
        m = re.match(r"^(.+?)收藏有「(.+?)」吗？$", q)
        if m:
            real = db["item2museum"].get(m.group(2), set())
            if m.group(1) in real:
                v.check("museum_has_item", q, f"是，{m.group(1)}收藏有「{m.group(2)}」。", a)
            else:
                v.check("museum_has_item", q, f"没有，「{m.group(2)}」收藏于{'、'.join(sorted(real))}。", a)
            continue
        m = re.match(r"^「(.+?)」(收藏于哪家博物馆？|现在收藏在哪家博物馆？)$", q)
        if m:
            v.check("museum_item_owner", q, "、".join(sorted(db["item2museum"].get(m.group(1), {"?"}))), a)
            continue
        m = re.match(r"^「(.+?)」是什么年代的藏品？$", q)
        if m and m.group(1) in db["dated"]:
            s = db["dated"][m.group(1)]
            neg = s.startswith("-")
            y = int(s.lstrip("+-").split("T")[0].split("-")[0])
            v.check("museum_item_year", q, fy(-y if neg else y), a)
            continue

        #: ── 区划 ──
        m = re.match(r"^(.+?)的面积是多少平方公里？$", q)
        if m:
            key = m.group(1)
            d = dist.get(key) or dist.get(key[3:]) or dist.get(key[2:])
            if d:
                v.check("dist_area", q, f"{d['area']} 平方公里", a)
                continue
        m = re.match(r"^(.+?)的人口大约是多少？$", q)
        if m:
            key = m.group(1)
            d = dist.get(key) or dist.get(key[3:]) or dist.get(key[2:])
            if d and d["pop"]:
                v.check("dist_pop", q, f"约 {d['pop']:,} 人", a)
                continue
        m = re.match(r"^(.+?)的人口密度大约是多少？$", q)
        if m:
            key = m.group(1)
            d = dist.get(key) or dist.get(key[3:]) or dist.get(key[2:])
            if d and d["pop"]:
                v.check("dist_density", q, f"约 {round(d['pop'] / d['area']):,} 人/平方公里", a)
                continue
        m = re.match(r"^(.+?)属于哪个城市？$", q)
        if m and m.group(1) in dist:
            v.check("dist_city", q, dist[m.group(1)]["city"], a)
            continue
        m = re.match(r"^(.+?)(面积最大|面积最小|人口最多|人口最少)的市辖区是哪个？$", q)
        if m and m.group(1) in db["city_districts"]:
            ds = db["city_districts"][m.group(1)]
            k = m.group(2)
            if k.startswith("面积"):
                d = max(ds, key=lambda x: x["area"]) if k == "面积最大" else min(ds, key=lambda x: x["area"])
                exp = f"{d['district']}（{d['area']} 平方公里）"
            else:
                dp = [x for x in ds if x["pop"]]
                d = max(dp, key=lambda x: x["pop"]) if k == "人口最多" else min(dp, key=lambda x: x["pop"])
                exp = f"{d['district']}（约 {d['pop']:,} 人）"
            v.check("dist_extreme", q, exp, a)
            continue
        m = re.match(r"^(.+?)共有多少个市辖区（本数据集口径）？$", q)
        if m and m.group(1) in db["city_districts"]:
            v.check("dist_count", q, f"{len(db['city_districts'][m.group(1)])} 个", a)
            continue
        m = re.match(r"^(.+?)和(.+?)哪个面积更大？$", q)
        if m:
            a1 = dist.get(m.group(1)) or dist.get(m.group(1)[3:]) or dist.get(m.group(1)[2:])
            b1 = dist.get(m.group(2)) or dist.get(m.group(2)[3:]) or dist.get(m.group(2)[2:])
            if a1 and b1:
                big, small = (a1, b1) if a1["area"] > b1["area"] else (b1, a1)
                v.check("dist_area_cmp", q, a.startswith(big["district"]), True)
                continue
        m = re.match(r"^(.+?)比(.+?)大多少平方公里？$", q)
        if m:
            a1 = dist.get(m.group(1)) or dist.get(m.group(1)[3:]) or dist.get(m.group(1)[2:])
            b1 = dist.get(m.group(2)) or dist.get(m.group(2)[3:]) or dist.get(m.group(2)[2:])
            if a1 and b1:
                v.check("dist_area_diff", q, f"{round(abs(a1['area'] - b1['area']), 2)} 平方公里", a)
                continue
        m = re.match(r"^(.+?)和(.+?)哪个人口更多？$", q)
        if m:
            a1 = dist.get(m.group(1)) or dist.get(m.group(1)[3:]) or dist.get(m.group(1)[2:])
            b1 = dist.get(m.group(2)) or dist.get(m.group(2)[3:]) or dist.get(m.group(2)[2:])
            if a1 and b1 and a1["pop"] and b1["pop"]:
                big, small = (a1, b1) if a1["pop"] > b1["pop"] else (b1, a1)
                v.check("dist_pop_cmp", q,
                        f"{big['district']}更多（约 {big['pop']:,} 人 vs 约 {small['pop']:,} 人）", a)
                continue
        m = re.match(r"^(.+?)比(.+?)的人口多多少？$", q)
        if m:
            a1 = dist.get(m.group(1)) or dist.get(m.group(1)[3:]) or dist.get(m.group(1)[2:])
            b1 = dist.get(m.group(2)) or dist.get(m.group(2)[3:]) or dist.get(m.group(2)[2:])
            if a1 and b1 and a1["pop"] and b1["pop"]:
                v.check("dist_pop_diff", q, f"约 {abs(a1['pop'] - b1['pop']):,} 人", a)
                continue
        m = re.match(r"^北京市原来的(.+?)现在属于哪个区？$", q)
        if m and m.group(1) in BJ_ABOLISHED:
            v.check("bj_abolished", q, f"{m.group(1)}已撤销，其辖区并入{BJ_ABOLISHED[m.group(1)]}。", a)
            continue

        #: ── 聚合类（计数 / 列举 / 极值 / 前驱后继）──
        if q == "中国共有多少项世界遗产被收录？":
            v.check("agg_whs_cn_count", q, f"{len(db['whs_china'])} 项（UNESCO 名录，抓取日口径）", a)
            continue
        if q == "数据集中一共收录了多少家中国博物馆？":
            v.check("agg_museum_count", q, f"{len(db['museum'])} 家", a)
            continue
        if q == "数据集中列入年份最早的世界遗产是哪一项？":
            first = min(db["whs_global"], key=lambda x: x["year"])
            nm = t2s(first["name"])
            if not any("\u4e00" <= c <= "\u9fff" for c in nm):
                nm = f"「{nm}」"
            v.check("agg_whs_first", q, f"{nm}（{first['year']}年，{t2s(first['countries'][0])}）", a)
            continue
        m = re.match(r"^(\d{4})年共有多少项遗址被列入世界遗产名录（本数据集）？$", q)
        if m:
            n = sum(1 for x in db["whs_global"] if x["year"] == int(m.group(1)))
            v.check("agg_whs_year_count", q, f"{n} 项", a)
            continue
        m = re.match(r"^(\d{4})年中国有哪几项世界遗产被列入？$", q)
        if m:
            names = sorted(t2s(x["name"]) for x in db["whs_china"] if x["year"] == int(m.group(1)))
            v.check("agg_whs_cn_year", q, "、".join(names), a)
            continue
        m = re.match(r"^(.+?)有几项世界遗产？$", q)
        if m:
            n = sum(1 for x in db["whs_china"] if m.group(1) in [t2s(p) for p in x.get("provinces", [])])
            v.check("agg_whs_prov_count", q, f"{n} 项", a)
            continue
        m = re.match(r"^数据集中(.+?)的一项世界遗产是哪一项？$", q)
        if m:
            cand = [t2s(x["name"]) for x in db["whs_china"]
                    if m.group(1) in [t2s(p) for p in x.get("provinces", [])]]
            v.check("agg_whs_prov_one", q, cand[0] if cand else "?", a)
            continue
        m = re.match(r"^(.+?)有多少项世界遗产在本数据集中？$", q)
        if m:
            n = sum(1 for x in db["whs_global"]
                    if m.group(1) in [t2s(c) for c in x["countries"]])
            v.check("agg_whs_country_count", q, f"{n} 项", a)
            continue
        m = re.match(r"^列举(.+?)的一项世界遗产。$", q)
        if m:
            def disp(x):
                nm = t2s(x["name"])
                if db["whs_dup"][nm] > 1:
                    nm = f"{t2s(x['countries'][0])}的{nm}"
                if not any("\u4e00" <= c <= "\u9fff" for c in nm):
                    nm = f"「{nm}」"
                return nm

            cand = [disp(x) for x in db["whs_global"]
                    if m.group(1) in [t2s(c) for c in x["countries"]]]
            v.check("agg_whs_list_one", q, a in cand, True)
            continue
        if q == "中国历代王朝中延续时间最长的是哪个？":
            d = max(dyn.items(), key=lambda kv: kv[1]["span"])
            v.check("agg_dyn_longest", q,
                    f"{d[0]}（{fy(d[1]['start'])}—{fy(d[1]['end'])}，共 {d[1]['span']} 年）", a)
            continue
        if q == "中国历代王朝中延续时间最短的是哪个？":
            mn = min(dd["span"] for dd in dyn.values())
            v.check("agg_dyn_shortest", q,
                    "、".join(f"{n}（{dd['span']} 年）" for n, dd in dyn.items() if dd["span"] == mn), a)
            continue
        if q == "中国历代王朝中建立时间最早的是哪个？":
            n, dd = min(dyn.items(), key=lambda kv: kv[1]["start"])
            v.check("agg_dyn_earliest", q, f"{n}（{fy(dd['start'])}）", a)
            continue
        m = re.match(r"^(.+?)(取代（取代自）哪个政权？|之后由哪个政权接替？)$", q)
        if m:
            rec = next((r for r in db["wd_dyn"] if t2s(r.get("name") or "") == m.group(1)), None)
            if rec:
                key = "follows" if m.group(2).startswith("取代") else "followed_by"
                exp = "、".join(t2s(x) for x in rec.get(key, [])[:3])
                v.check("agg_dyn_succession", q, exp, a)
                continue

        v.miss(q)

    total = len(items)
    verified = sum(v.ok.values())
    fams = {k: {"checked": v.fam[k], "ok": v.ok[k], "bad": v.fam[k] - v.ok[k]}
            for k in sorted(v.fam)}
    print(f"校验 {total:,} 条：可独立重算 {sum(v.fam.values()):,} 条，"
          f"其中一致 {verified:,} 条，不一致 {sum(v.fam.values()) - verified:,} 条；"
          f"未覆盖 {sum(v.unmatched.values()):,} 条")
    for k, s in fams.items():
        mark = "✓" if s["bad"] == 0 else "✗"
        print(f"  {mark} {k:22s} {s['ok']:>7,}/{s['checked']:>7,}")
    if v.bad:
        print("\n不一致样例：")
        for b in v.bad[:10]:
            print(f"  [{b['family']}] {b['prompt']}\n    期望 {b['expected'][:60]} | 实际 {b['got'][:60]}")
    if v.unmatched:
        print("\n未覆盖题干前缀（前 10）：")
        for k, c in v.unmatched.most_common(10):
            print(f"  {c:>6,}  {k}  例：{v.unmatched_ex[k][0][:50]}")

    rep = load(REPORT)
    rep["verification"] = {
        "total": total,
        "independently_recomputed": sum(v.fam.values()),
        "matched": verified,
        "failed": sum(v.fam.values()) - verified,
        "unmatched": sum(v.unmatched.values()),
        "families": fams,
        "failures": v.bad[:40],
        "unmatched_prefix": {k: {"count": c, "examples": v.unmatched_ex[k]}
                             for k, c in v.unmatched.most_common(20)},
    }
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n校验结果已写入 {REPORT} 的 verification 段")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
