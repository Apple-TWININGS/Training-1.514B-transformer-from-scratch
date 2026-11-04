#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""抓化学三块（MIT OCW 5.111 / CK-12 / OpenStax 化学），抽成纯文本 md。

用户 2026-10-31：「MIT OCW 5.111 + CK-12 + OpenStax 化学 这三块 OKOK」

三块的抓法不同
--------------
* **OpenStax**：官方 PDF 有文本层，用 pymupdf 直抽（最干净，公式保留最好）；
* **MIT OCW 5.111**：课程页面是静态 HTML（讲义、习题、考试），抓页面正文；
* **CK-12**：FlexBook 页面，抓正文段落。

产物
----
    E:\\_chem\\<source>\\<name>.txt      每份一个文本
    E:\\_chem\\_index.csv               来源/名称/字符数/URL
"""
from __future__ import annotations

import csv
import pathlib
import re
import time
import urllib.request

OUT = pathlib.Path(r"E:\_chem")
UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}

OPENSTAX = [
    ("https://openstax.org/details/books/chemistry-2e", "chemistry-2e"),
    ("https://openstax.org/details/books/chemistry-atoms-first-2e", "chemistry-atoms-first-2e"),
]
MIT = "https://ocw.mit.edu/courses/5-111sc-principles-of-chemical-science-fall-2014/"
CK12 = [
    "https://www.ck12.org/chemistry/",
]


def fetch(url: str, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def html_text(html: str) -> str:
    h = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    h = re.sub(r"<style.*?</style>", " ", h, flags=re.S | re.I)
    h = re.sub(r"<br\s*/?>|<\\/p>|<\\/div>|<\\/li>", "\n", h, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", h)
    t = re.sub(r"&nbsp;", " ", t)
    t = re.sub(r"&amp;", "&", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def save(kind: str, name: str, text: str, url: str, rows: list[list]) -> None:
    d = OUT / kind
    d.mkdir(parents=True, exist_ok=True)
    p = d / (re.sub(r"[^\w\u4e00-\u9fff\-]+", "_", name)[:80] + ".txt")
    p.write_text(text, encoding="utf-8")
    rows.append([kind, name, len(text), url])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[list] = []

    # 1) OpenStax：页面里找 PDF 链接
    for url, name in OPENSTAX:
        try:
            html = fetch(url)
            pdfs = re.findall(r'https://[^"\']+\.pdf', html)
            pdfs = [p for p in pdfs if "chemistry" in p.lower()][:1]
            if pdfs:
                tmp = OUT / "_tmp.pdf"
                with urllib.request.urlopen(urllib.request.Request(pdfs[0], headers=UA),
                                            timeout=300) as r, open(tmp, "wb") as f:
                    f.write(r.read())
                import pymupdf as fitz
                doc = fitz.open(tmp)
                text = "\n\n".join(doc[i].get_text("text") or "" for i in range(doc.page_count))
                doc.close()
                tmp.unlink(missing_ok=True)
                save("openstax", name, text, pdfs[0], rows)
                print(f"  OpenStax {name}: {len(text):,} 字符")
            else:
                save("openstax", name, html_text(html), url, rows)
                print(f"  OpenStax {name}: 页面正文（没找到 PDF）")
        except Exception as e:  # noqa: BLE001
            print(f"  OpenStax {name} 失败 {type(e).__name__}: {e}")
        time.sleep(1)

    # 2) MIT OCW 5.111：主页面 + 子页面链接
    try:
        html = fetch(MIT)
        save("mit_ocw", "5.111 首页", html_text(html), MIT, rows)
        subs = set(re.findall(r'href="(' + re.escape(MIT) + r'[^"#]+)"', html))
        for u in list(subs)[:25]:
            if any(k in u for k in ("pages", "resources", "exams", "assignments", "lecture")):
                try:
                    save("mit_ocw", u.rstrip("/").split("/")[-1], html_text(fetch(u)), u, rows)
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.3)
        print(f"  MIT OCW: {sum(1 for r in rows if r[0] == 'mit_ocw')} 页")
    except Exception as e:  # noqa: BLE001
        print(f"  MIT OCW 失败 {type(e).__name__}: {e}")

    # 3) CK-12：目录页（真实 FlexBook 页面需 JS，先存目录与可见正文）
    for u in CK12:
        try:
            save("ck12", "chemistry 目录", html_text(fetch(u)), u, rows)
            print(f"  CK-12: 目录页已存")
        except Exception as e:  # noqa: BLE001
            print(f"  CK-12 失败 {type(e).__name__}: {e}")

    with open(OUT / "_index.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "name", "chars", "url"])
        w.writerows(rows)
    total = sum(r[2] for r in rows)
    print(f"\n共 {len(rows)} 份 · {total:,} 字符 ≈ {total / 1.9 / 1e6:.2f}M token → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
