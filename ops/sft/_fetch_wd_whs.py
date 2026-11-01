"""世界遗产：UNESCO 官方 XML（年份/类别/国家）+ Wikidata P2614（中文名/中文国名）
+ zh.wikipedia《中国世界遗产》表格（中国项的省份/类别）。

产出 `wd_whs.json`：
  · global：全球 1273 项里取前 N（按列入年份、dossier 排序确定），带中文名/国名/年份/类别
  · china ：states 含 China 的全部项目（含跨国项目），额外带省份
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET

from _parse_dynasty_table import strip_wiki
from _wd_cache import EV, dump, http_bytes, qid, sparql, val, wiki_api

XML_URL = "https://whc.unesco.org/en/list/xml/"
GLOBAL_TAKE = 1000

#: UNESCO XML 的 `regions` 枚举 → 中文
REGION_ZH = {
    "Africa": "非洲",
    "Arab States": "阿拉伯国家",
    "Asia and the Pacific": "亚洲和太平洋地区",
    "Europe and North America": "欧洲和北美地区",
    "Latin America and the Caribbean": "拉丁美洲和加勒比地区",
}

#: 省级行政区名称的繁→简对照（仅用于把维基表格里的「位置」列统一成简体）
PROV = {
    "北京市": "北京市", "天津市": "天津市", "上海市": "上海市", "重慶市": "重庆市",
    "河北省": "河北省", "山西省": "山西省", "遼寧省": "辽宁省", "吉林省": "吉林省",
    "黑龍江省": "黑龙江省", "江蘇省": "江苏省", "浙江省": "浙江省", "安徽省": "安徽省",
    "福建省": "福建省", "江西省": "江西省", "山東省": "山东省", "河南省": "河南省",
    "湖北省": "湖北省", "湖南省": "湖南省", "廣東省": "广东省", "海南省": "海南省",
    "四川省": "四川省", "貴州省": "贵州省", "雲南省": "云南省", "陝西省": "陕西省",
    "甘肅省": "甘肃省", "青海省": "青海省", "台灣省": "台湾省",
    "內蒙古自治區": "内蒙古自治区", "廣西壯族自治區": "广西壮族自治区",
    "西藏自治區": "西藏自治区", "寧夏回族自治區": "宁夏回族自治区",
    "新疆維吾爾自治區": "新疆维吾尔自治区", "香港特別行政區": "香港特别行政区",
    "澳門特別行政區": "澳门特别行政区",
}

WD_MAP = """
SELECT ?s ?sLabel ?id ?cLabel WHERE {
  ?s wdt:P757 ?id .
  OPTIONAL { ?s wdt:P17 ?c }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
"""


def load_unesco() -> list[dict]:
    raw = http_bytes(XML_URL, "unesco_whc_xml", accept="application/xml,text/xml,*/*")
    root = ET.fromstring(raw)
    out = []
    for r in root.findall("row"):
        def t(tag):
            return (r.findtext(tag) or "").strip()

        def tl(tag):
            return [x.strip() for x in t(tag).split(",") if x.strip()]

        out.append({
            "id": t("id_number"),
            "dossier": t("dossier"),
            "site": t("site"),
            "year": t("date_inscribed"),
            "category": t("category"),
            "region": t("regions"),
            "states": tl("states"),
            "iso": tl("iso_code"),
            "secondary_dates": t("secondary_dates"),
            "transnational": t("transnational"),
            "danger": t("danger"),
        })
    print(f"  UNESCO XML：{len(out)} 项（{root.get('rows')} 行 / {root.get('columns')} 列）")
    return out


def parse_china_table() -> dict[str, dict]:
    """zh.wikipedia《中华人民共和国世界遗产列表》表格 → {unesco_id: {...}}。"""
    r = wiki_api({"action": "parse", "page": "中国世界遗产", "prop": "wikitext",
                  "formatversion": "2", "redirects": "1"}, "page_cn_whs2")
    text = r["parse"]["wikitext"]
    i = text.find("入選年份")
    while i > 0:
        start = text.rfind("{|", 0, i)
        end = text.find("|}", i)
        if start >= 0 and end > 0 and (i - start) < 4000:
            break
        i = text.find("入選年份", i + 1)
    else:
        i = -1
    if i < 0:
        print("  ⚠ 未找到《中国世界遗产》表格")
        return {}
    table = text[start:end]
    blocks = table.split("\n|-")
    out = {}
    for b in blocks:
        if "UNESCO" in b and "名稱" in b:
            continue
        lines = [x for x in b.split("\n") if x.strip()]
        if not lines:
            continue
        #: 首行是 `!scope=row ... | [[名稱]]`
        head = lines[0]
        if not head.lstrip().startswith("!"):
            continue
        name_raw = head.split("|", 1)[-1]
        name = strip_wiki(name_raw)
        cells = [strip_wiki(x[1:]) for x in lines[1:] if x.startswith("|")]
        raw_cells = [x[1:] for x in lines[1:] if x.startswith("|")]
        if len(cells) < 4:
            continue
        #: 去掉图片列
        keep = [(c, rc) for c, rc in zip(cells, raw_cells) if "File:" not in rc]
        if len(keep) < 3:
            continue
        cells = [c for c, _ in keep]
        raw_cells = [rc for _, rc in keep]
        pos, yr, ids = cells[0], cells[1], cells[2]
        provinces = [PROV.get(p.strip(), p.strip()) for p in pos.split("、") if p.strip()]
        years = [int(y) for y in __import__("re").findall(r"(\d{4})年", yr)]
        idlist = __import__("re").findall(r"(\d{2,4})", ids)
        cat_txt = "".join(raw_cells[2])
        cats = set()
        if "複" in cat_txt or "双" in cat_txt or "雙" in cat_txt:
            cats.add("複合遺產")
        if "文" in cat_txt:
            cats.add("文化遺產")
        if "自" in cat_txt:
            cats.add("自然遺產")
        rec = {"name": name, "provinces": provinces, "years": years,
               "ids": idlist, "cat_marks": sorted(cats)}
        for iid in idlist:
            out.setdefault(iid, rec)
    print(f"  《中国世界遗产》表格：{len({id(x) for x in out.values()})} 项，"
          f"{len(out)} 个 UNESCO 编号可对齐")
    return out


Q_COUNTRY = """
SELECT ?c ?cLabel ?en WHERE {
  VALUES ?en { %s }
  ?c rdfs:label ?en ; wdt:P31/wdt:P279* wd:Q6256 .
  SERVICE wikibase:label { bd:serviceParam wikibase:language "zh-hans,zh,en". }
}
"""


def zh_country_map(names: list[str]) -> dict[str, str]:
    """英文国名 → 中文国名（Wikidata 反查）。"""
    if not names:
        return {}
    vals = " ".join(f'"{n}"@en' for n in names)
    rows = sparql(Q_COUNTRY % vals, "whs_country_zh")
    out = {}
    for b in rows:
        en, zh = val(b, "en"), val(b, "cLabel")
        if en and zh and any("\u4e00" <= c <= "\u9fff" for c in zh):
            out.setdefault(en, zh)
    print(f"    英文国名 {len(names)} 个 → 中文映射 {len(out)} 个")
    return out


def main():
    base = load_unesco()

    print("  Wikidata P2614 映射查询…")
    rows = sparql(WD_MAP, "whs_p2614_map")
    print(f"    返回 {len(rows)} 行")
    wd: dict[str, dict] = {}
    for b in rows:
        iid = val(b, "id")
        if not iid:
            continue
        r = wd.setdefault(iid, {"name": None, "countries": []})
        nm = val(b, "sLabel")
        if nm and (r["name"] is None or (any("\u4e00" <= c <= "\u9fff" for c in nm)
                                        and not any("\u4e00" <= c <= "\u9fff" for c in r["name"]))):
            r["name"] = nm
        cl = val(b, "cLabel")
        if cl and cl not in r["countries"]:
            r["countries"].append(cl)

    cn_table = parse_china_table()

    def cjk(s):
        return bool(s) and any("\u4e00" <= c <= "\u9fff" for c in s)

    global_rows, china_rows, matched = [], [], 0
    for x in base:
        w = wd.get(x["id"], {})
        zh = w.get("name") if cjk(w.get("name")) else None
        if zh:
            matched += 1
        rec = {
            "id": x["id"],
            "name_en": x["site"],
            "name": zh or x["site"],
            "zh": bool(zh),
            "year": int(x["year"]) if x["year"].isdigit() else None,
            "category": {"Cultural": "文化遗产", "Natural": "自然遗产",
                         "Mixed": "复合遗产"}.get(x["category"], x["category"]),
            "countries": [c for c in w.get("countries", []) if cjk(c)] or x["states"],
            "states_en": x["states"],
            "region": "/".join(REGION_ZH.get(r.strip(), r.strip())
                               for r in x["region"].split(",") if r.strip()),
            "transnational": x["transnational"] == "1",
        }
        if "China" in x["states"]:
            rec["in_china"] = True
            t = cn_table.get(x["id"])
            if t:
                rec["cn_table_name"] = t["name"]
                if t["provinces"]:
                    rec["provinces"] = t["provinces"]
                if len(t["years"]) > 1:
                    rec["ext_years"] = t["years"]
        global_rows.append(rec)
        if rec.get("in_china"):
            china_rows.append(rec)

    #: ── 英文国名（Wikidata 未链到中文标签的）反查中文 ──
    need = sorted({c for r in global_rows for c in r["countries"]
                   if not cjk(c)})
    zhmap = zh_country_map(need) if need else {}
    fixed = 0
    for r in global_rows + china_rows:
        cs = []
        for c in r["countries"]:
            if cjk(c):
                cs.append(c)
            else:
                cs.append(zhmap.get(c, ""))
                if zhmap.get(c):
                    fixed += 1
        r["countries"] = [c for c in cs if c]
        if not r["countries"]:
            r["countries"] = r["states_en"]
    print(f"  英文国名替换成中文 {fixed} 处；仍为英文的 "
          f"{sum(1 for r in global_rows for c in r['countries'] if not cjk(c))} 处")

    #: 全球子集：按 (年份, id) 排序后取前 GLOBAL_TAKE 项，确定性可复现
    g = sorted([r for r in global_rows if r["year"]], key=lambda r: (r["year"], r["id"]))
    g_take = g[:GLOBAL_TAKE]
    print(f"  全球 {len(global_rows)} 项 → 取 {len(g_take)} 项；中文名覆盖 {matched}/{len(global_rows)}")
    print(f"  中国项（states 含 China）：{len(china_rows)} 项，"
          f"其中带省份 {sum(1 for r in china_rows if r.get('provinces'))} 项")
    for r in china_rows[:3]:
        print("   ", r)

    dump(EV / "wd_whs.json", {
        "source": ("UNESCO World Heritage List XML (whc.unesco.org/en/list/xml/) "
                   "+ Wikidata P2614 映射中文名/国名 + zh.wikipedia《中国世界遗产》省份"),
        "unesco_total": len(global_rows),
        "global": g_take,
        "china": china_rows,
        "zh_name_coverage": matched,
    })


if __name__ == "__main__":
    raise SystemExit(main() or 0)
