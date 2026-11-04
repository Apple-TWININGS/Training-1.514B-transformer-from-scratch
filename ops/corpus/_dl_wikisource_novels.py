"""从维基文库抓古典小说全文（公版，CC BY-SA），走前缀枚举子页面。

为什么不能直接抓主页面
----------------------
维基文库的《紅樓夢》主页面只是**章节目录**（12KB），正文在 `紅樓夢/第001回` 这类子页面。
所以要 `list=allpages&apprefix=紅樓夢/` 枚举，再逐页取 wikitext。

礼节
----
· 每请求间隔 2.5 秒（30 req/min，远低于限额）
· 磁盘缓存，重跑不重复请求
· 只取 namespace 0（正文）

用法
----
    python _dl_wikisource_novels.py --book 紅樓夢
    python _dl_wikisource_novels.py --all
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

API = "https://zh.wikisource.org/w/api.php"
UA = {"User-Agent": "dsh-corpus-research/1.0 (project research)"}
CACHE = pathlib.Path(r"D:\my_projects\_dsh_gpu\_ws_pages")
CACHE.mkdir(parents=True, exist_ok=True)
OUT = pathlib.Path(r"D:\_classic_novels")
OUT.mkdir(parents=True, exist_ok=True)

BOOKS = ["紅樓夢", "三國演義", "水滸傳", "西遊記", "儒林外史", "金瓶梅",
         "醒世恆言", "喻世明言", "警世通言", "初刻拍案驚奇", "二刻拍案驚奇",
         "封神演義", "東周列國志"]


def api(params: dict, tries: int = 6) -> dict:
    key = re.sub(r"[^\w.-]", "_", str(params.get("apprefix") or params.get("titles") or "x"))[:90]
    cf = CACHE / (key + ".json")
    if cf.exists():
        try:
            return json.loads(cf.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    q = urllib.parse.urlencode({**params, "format": "json"})
    delay = 4.0
    for i in range(tries):
        try:
            req = urllib.request.Request(f"{API}?{q}", headers=UA)
            with urllib.request.urlopen(req, timeout=40) as r:
                d = json.loads(r.read().decode("utf-8"))
            cf.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            time.sleep(2.5)
            return d
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                print(f"    ❌ {key}: {type(e).__name__}", flush=True)
                return {}
            time.sleep(delay)
            delay = min(delay * 1.8, 40)


def list_pages(prefix: str) -> list[str]:
    out, cont = [], {}
    while True:
        d = api({"action": "query", "list": "allpages", "apprefix": prefix,
                 "apnamespace": 0, "aplimit": 500, **cont})
        for p in d.get("query", {}).get("allpages", []):
            out.append(p["title"])
        if "continue" in d:
            cont = d["continue"]
        else:
            break
    return out


def strip_wiki(t: str) -> str:
    """把 wikitext 粗略清成纯文本（保留正文，去模板/链接/注释）。"""
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"\{\{[^{}]*\}\}", "", t)          #: 简单模板
    for _ in range(3):
        t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\{\|.*?\|\}", "", t, flags=re.S)  #: 表格
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"'''?|<[^>]+>", "", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def get_text(title: str) -> str:
    d = api({"action": "query", "prop": "revisions", "rvprop": "content",
             "rvslots": "main", "titles": title, "redirects": 1})
    pages = d.get("query", {}).get("pages", {})
    p = next(iter(pages.values()), {})
    revs = p.get("revisions") or []
    if not revs:
        return ""
    return strip_wiki(revs[0]["slots"]["main"]["*"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    books = BOOKS if a.all else ([a.book] if a.book else [])

    for b in books:
        dst = OUT / f"{b}.txt"
        if dst.is_file() and dst.stat().st_size > 100_000:
            print(f"  {b}: 已存在 {dst.stat().st_size/1024:.0f} KB，跳过", flush=True)
            continue
        pages = list_pages(b + "/")
        print(f"\n{b}: {len(pages)} 个子页面", flush=True)
        if not pages:
            print(f"  ⚠️ 没有子页面（可能是单页条目，改用主页面）", flush=True)
            txt = get_text(b)
            if len(txt) > 5000:
                dst.write_text(txt, encoding="utf-8")
                print(f"  主页面 {len(txt):,} 字 → {dst}", flush=True)
            continue
        parts = []
        for i, p in enumerate(pages, 1):
            t = get_text(p)
            if len(t) > 50:
                parts.append(f"\n\n## {p.split('/')[-1]}\n\n{t}")
            if i % 20 == 0:
                print(f"   {i}/{len(pages)} 页 · 累计 {sum(len(x) for x in parts):,} 字", flush=True)
        body = "".join(parts)
        if len(body) > 5000:
            dst.write_text(body, encoding="utf-8")
            print(f"  ✅ {b}: {len(body):,} 字 → {dst}", flush=True)
        else:
            print(f"  ⚠️ {b}: 只取到 {len(body):,} 字，可能页面结构不同", flush=True)


if __name__ == "__main__":
    main()
