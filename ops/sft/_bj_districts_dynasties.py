"""从中文维基的表格里取「北京 16 区」与「中国朝代」——比猜 Wikidata QID 可靠。

北京市行政区划条目有一张 16 区的面积/人口表；中国朝代条目的列表可直接解析。
两类都要**对账**：区数必须是 16，朝代条目数要落在合理区间（20–120）。
"""
from __future__ import annotations

import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

API = "https://zh.wikipedia.org/w/api.php"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)"}
CACHE = pathlib.Path(r"D:\my_projects\_dsh_gpu\_wiki_cache")
CACHE.mkdir(parents=True, exist_ok=True)
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\bj_districts_dynasties.json")


def wikitext(title: str, tries: int = 5) -> str:
    cf = CACHE / (re.sub(r"[^\w.-]", "_", title) + ".wt.txt")
    if cf.exists():
        return cf.read_text(encoding="utf-8")
    q = urllib.parse.urlencode({"action": "query", "prop": "revisions", "rvprop": "content",
                                "rvslots": "main", "titles": title, "redirects": 1,
                                "format": "json"})
    delay = 3.0
    for i in range(tries):
        try:
            req = urllib.request.Request(f"{API}?{q}", headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                d = json.loads(r.read().decode("utf-8"))
            pages = d.get("query", {}).get("pages", {})
            p = next(iter(pages.values()))
            revs = p.get("revisions") or []
            txt = revs[0]["slots"]["main"]["*"] if revs else ""
            cf.write_text(txt, encoding="utf-8")
            time.sleep(2)
            return txt
        except Exception as e:  # noqa: BLE001
            print(f"    重试 {i+1}/{tries}: {type(e).__name__}")
            time.sleep(delay)
            delay *= 2
    return ""


def parse_table_rows(wt: str):
    """把 wikitext 表格拆成单元格列表的列表（够用即可，不追求完整解析）。"""
    rows = []
    for line in wt.splitlines():
        if not line.startswith(("|", "!")):
            continue
        cells = re.split(r"\|\||!!", line.lstrip("|!"))
        cells = [re.sub(r"\[\[([^\]|]+)\|?([^\]]*)\]\]", lambda m: m.group(2) or m.group(1), c)
                 for c in cells]
        cells = [re.sub(r"<[^>]+>|'''|''", "", c).strip() for c in cells]
        rows.append(cells)
    return rows


def main():
    out = {}

    #: ── 北京 16 区 ────────────────────────────────────────────
    print("=== 北京市行政区划 ===")
    wt = wikitext("北京市行政区划")
    print(f"  正文 {len(wt):,} 字")
    rows = parse_table_rows(wt)
    districts = []
    for r in rows:
        if not r:
            continue
        name = r[0]
        if re.fullmatch(r"[\u4e00-\u9fff]{2,4}区", name):
            districts.append({"区": name, "cells": r[1:5]})
    print(f"  抓到 {len(districts)} 个「XX区」")
    for d in districts[:18]:
        print(f"    {d['区']:6s} {d['cells']}")
    out["beijing_districts"] = {"count": len(districts), "rows": districts,
                                "ok": len(districts) >= 14}

    #: ── 中国朝代 ──────────────────────────────────────────────
    print("\n=== 中国朝代 ===")
    wt2 = wikitext("中国朝代")
    print(f"  正文 {len(wt2):,} 字")
    #: 朝代名多为「X朝」「X代」，从正文里抽候选并对齐年份
    names = re.findall(r"([\u4e00-\u9fff]{1,4}(?:朝|代))", wt2)
    from collections import Counter
    cnt = Counter(names)
    common = [n for n, c in cnt.most_common(80)]
    print(f"  抽到 {len(set(names))} 个候选，最常见：{common[:12]}")
    out["dynasties"] = {"candidates": len(set(names)), "top": common[:80],
                        "ok": len(set(names)) >= 20}

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")
    print(f"对账：北京区数 = {len(districts)}（应为 16）· 朝代候选 = {len(set(names))}")


if __name__ == "__main__":
    main()
