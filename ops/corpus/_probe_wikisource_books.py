"""探一下维基文库（zh.wikisource）上有哪些中文书籍全本可抓。

策略：对一个候选书名，用 `list=allpages&apprefix=<书名>/` 数子页面（章回）；
没有子页面时再用 `list=search` 看是否有单页全文。只读，不发下载。
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request

API = "https://zh.wikisource.org/w/api.php"
UA = {"User-Agent": "corpus-probe/1.0 (research; contact: local)"}

CANDIDATES = [
    # 四大名著
    "紅樓夢", "三國演義", "水滸傳", "西遊記",
    # 其他古典小说
    "金瓶梅", "儒林外史", "封神演義", "東周列國志", "鏡花緣", "聊齋志異",
    "喻世明言", "警世通言", "醒世恆言", "初刻拍案驚奇", "二刻拍案驚奇",
    # 近现代（公版：作者 1975 年前逝世）
    "吶喊", "彷徨", "朝花夕拾", "野草", "阿Q正傳", "狂人日記",
    "駱駝祥子", "茶館", "月牙兒", "沉淪", "春風沉醉的晚上",
    "背影", "荷塘月色", "再別康橋", "生死場", "呼蘭河傳",
    "胡適文存", "中國哲學史大綱",
]


def api(params: dict) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as f:
        return json.loads(f.read().decode("utf-8"))


def subpages(title: str) -> list[str]:
    out: list[str] = []
    cont = {}
    while True:
        d = api({"action": "query", "list": "allpages", "apprefix": title + "/",
                 "aplimit": "500", "apnamespace": "0", **cont})
        out += [p["title"] for p in d.get("query", {}).get("allpages", [])]
        if "continue" in d:
            cont = d["continue"]
        else:
            break
    return out


def exists(title: str) -> bool:
    d = api({"action": "query", "titles": title, "prop": "info"})
    pages = d.get("query", {}).get("pages", [])
    return bool(pages) and not pages[0].get("missing")


def wordcount(title: str) -> int:
    d = api({"action": "parse", "page": title, "prop": "wikitext"})
    wt = d.get("parse", {}).get("wikitext", "")
    return len(wt)


def main() -> int:
    only = sys.argv[1:]
    names = only or CANDIDATES
    print(f"{'书名':<12}{'子页':>6}{'单页':>6}{'wikitext 字':>12}")
    for t in names:
        try:
            subs = subpages(t)
            has = exists(t)
            wc = wordcount(subs[0]) if subs else (wordcount(t) if has else 0)
            print(f"{t:<12}{len(subs):>6}{'有' if has else '-':>6}{wc:>12,}")
        except Exception as e:
            print(f"{t:<12} 出错 {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
