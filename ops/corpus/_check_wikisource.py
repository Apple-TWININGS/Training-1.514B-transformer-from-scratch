"""查维基文库（zh.wikisource.org）对这批古典小说的收录情况。

为什么要查
----------
ctext.org 的书目里有全部这些书，但它 Cloudflare 拦截 + 全文需订阅，抓站不合规。
维基文库是 CC BY-SA，可以合法取。问题只是「覆盖是否完整」。

做法
----
对每个书名调 `action=query&prop=info|revisions&rvprop=size` 看页面是否存在、有多大。
大 → 全文在；小 → 只有目录/重定向。
"""
from __future__ import annotations

import json
import pathlib
import time
import urllib.parse
import urllib.request

API = "https://zh.wikisource.org/w/api.php"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)"}
CACHE = pathlib.Path(r"D:\my_projects\_dsh_gpu\_ws_cache")
CACHE.mkdir(parents=True, exist_ok=True)

TITLES = ["紅樓夢", "三國演義", "水滸傳", "西遊記", "儒林外史", "金瓶梅",
          "醒世恆言", "喻世明言", "警世通言", "初刻拍案驚奇", "二刻拍案驚奇",
          "封神演義", "東周列國志", "紅樓夢/第001回", "三國演義/第001回"]


def q(titles: list[str]) -> dict:
    key = "t_" + str(hash(tuple(titles)) % 10**8)
    cf = CACHE / (key + ".json")
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    params = {"action": "query", "prop": "info|revisions", "rvprop": "size|timestamp",
              "titles": "|".join(titles), "format": "json", "redirects": 1}
    url = f"{API}?{urllib.parse.urlencode(params)}"
    for i in range(4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                d = json.loads(r.read().decode("utf-8"))
            cf.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            time.sleep(1.5)
            return d
        except Exception as e:  # noqa: BLE001
            print(f"    重试 {i+1}: {type(e).__name__}")
            time.sleep(3 * (i + 1))
    return {}


def main():
    print(f"{'书名':16s}{'状态':8s}{'字节':>12s}  子页面提示")
    total_ok = 0
    for t in TITLES:
        d = q([t])
        pages = d.get("query", {}).get("pages", {})
        p = next(iter(pages.values()), {})
        if "missing" in p:
            print(f"{t:16s}{'缺失':8s}{'-':>12s}")
            continue
        sz = (p.get("revisions") or [{}])[0].get("size", 0)
        ok = "✅ 有" if sz > 3000 else ("⚠️ 很小" if sz else "?")
        if sz > 3000:
            total_ok += 1
        print(f"{t:16s}{ok:8s}{sz:>12,}")
    print(f"\n{total_ok}/{len(TITLES)} 个页面存在且 >3KB")

    #: 再看「分类:紅樓夢」这类分类下有多少子页面
    for cat in ["Category:紅樓夢", "Category:三國演義", "Category:水滸傳",
                "Category:西遊記", "Category:金瓶梅"]:
        d = q([]) if False else None
        params = {"action": "query", "list": "categorymembers", "cmtitle": cat,
                  "cmlimit": 500, "format": "json"}
        key = "c_" + cat.replace(":", "_")
        cf = CACHE / (key + ".json")
        if cf.exists():
            dd = json.loads(cf.read_text(encoding="utf-8"))
        else:
            try:
                req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}",
                                             headers=UA)
                with urllib.request.urlopen(req, timeout=40) as r:
                    dd = json.loads(r.read().decode("utf-8"))
                cf.write_text(json.dumps(dd, ensure_ascii=False), encoding="utf-8")
                time.sleep(1.5)
            except Exception:  # noqa: BLE001
                dd = {}
        n = len(dd.get("query", {}).get("categorymembers", []))
        print(f"  {cat:22s} {n:>4d} 个子页面")


if __name__ == "__main__":
    main()
