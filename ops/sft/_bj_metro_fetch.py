"""抓取北京地铁 30 条线路的站序表，并用官方数字做校验。

校验基准（维基「北京地铁」条目，截至 2025-12-27）
    30 条运营线路 · 910 km · 538 座车站 · 106 座换乘站

做法
----
① 列出 30 条线（从「北京地铁车站列表」的 == 线名 == 小标题里取）
② 逐条取 wikitext，解析「车站列表」段落里的站点（通常是 * [[XX站]] 或编号列表）
③ 统计：线路数、站序长度、全局唯一站数、换乘站（出现在 ≥2 条线上）数
④ 与官方数字比对，偏差 >5% 就说明解析不可靠，需要换解析策略
"""
from __future__ import annotations

import json
import pathlib
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

API = "https://zh.wikipedia.org/w/api.php"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)"}
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\bj_metro.json")


CACHE = pathlib.Path(r"D:\my_projects\_dsh_gpu\_wiki_cache")
CACHE.mkdir(parents=True, exist_ok=True)


def get(params: dict, tries: int = 5) -> dict:
    """带磁盘缓存 + 429 退避的请求（维基对匿名请求限流很紧）。"""
    key = re.sub(r"[^0-9A-Za-z_.-]", "_", str(params.get("titles") or params.get("list") or "x"))[:80]
    cf = CACHE / (key + ".json")
    if cf.exists():
        try:
            return json.loads(cf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    q = urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(f"{API}?{q}", headers=UA)
    delay = 3.0
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read().decode("utf-8"))
            cf.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            time.sleep(2.0)          #: 主动限速，避免再次 429
            return d
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    raise RuntimeError("请求失败（%d 次重试）：%s" % (tries, params.get("titles")))


def wikitext(title: str) -> str:
    d = get({"action": "query", "prop": "revisions", "rvprop": "content",
             "rvslots": "main", "titles": title, "redirects": 1})
    pages = d.get("query", {}).get("pages", {})
    p = next(iter(pages.values()))
    revs = p.get("revisions") or []
    if not revs:
        return ""
    return revs[0]["slots"]["main"]["*"]


def main():
    #: ① 线名清单
    base = wikitext("北京地铁车站列表")
    lines = re.findall(r"^==\s*([^=\n]+?)\s*==$", base, re.M)
    lines = [x.strip() for x in lines if "站" not in x[:2] or "线" in x]
    print(f"从列表条目里取到 {len(lines)} 个线名：{lines[:8]} …")

    #: 官方数字（从 Beijing metro 条目正文抓）
    txt = wikitext("北京地铁")
    m1 = re.search(r"共有(\d+)条运营线路", txt)
    m2 = re.search(r"有(\d+)座运营车站", txt)
    m3 = re.search(r"换乘站(\d+)座", txt)
    official = {"lines": int(m1.group(1)) if m1 else None,
                "stations": int(m2.group(1)) if m2 else None,
                "interchanges": int(m3.group(1)) if m3 else None}
    print(f"官方数字：{official}")

    #: ② 逐线取站序
    stations_of = {}
    for ln in lines:
        title = ln if ln.startswith("北京地铁") else f"北京地铁{ln}"
        wt = wikitext(title)
        if not wt:
            print(f"  ❌ {title} 取不到")
            continue
        #: 站点常见形态：[[XX站]] 或 [[XX站|XX]]；排除「换乘站」「车站」等通名
        cands = re.findall(r"\[\[([^\]|]+站)(?:\|[^\]]*)?\]\]", wt)
        seen, ordered = set(), []
        for c in cands:
            c = c.strip()
            if c in seen or len(c) < 3:
                continue
            if c in ("车站", "换乘站", "地下站", "高架站"):
                continue
            seen.add(c)
            ordered.append(c)
        stations_of[title] = ordered
        print(f"  {title:22s} 抽到 {len(ordered):3d} 个站")

    #: ③ 统计
    allst = Counter()
    for ln, st in stations_of.items():
        for s in st:
            allst[s] += 1
    uniq = len(allst)
    transfers = sum(1 for s, c in allst.items() if c >= 2)
    print(f"\n解析结果：{len(stations_of)} 条线 · 唯一站 {uniq} · 出现在多线的站 {transfers}")

    verdict = {}
    if official["stations"]:
        dev = (uniq - official["stations"]) / official["stations"] * 100
        verdict["stations"] = {"parsed": uniq, "official": official["stations"],
                               "dev_pct": round(dev, 1)}
        print(f"  车站数偏差：{dev:+.1f}%")
    if official["interchanges"]:
        dev2 = (transfers - official["interchanges"]) / official["interchanges"] * 100
        verdict["interchanges"] = {"parsed": transfers, "official": official["interchanges"],
                                   "dev_pct": round(dev2, 1)}
        print(f"  换乘站偏差：{dev2:+.1f}%")

    OUT.write_text(json.dumps({"official": official, "verdict": verdict,
                               "lines": {k: v for k, v in stations_of.items()}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    main()
