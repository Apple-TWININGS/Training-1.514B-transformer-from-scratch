"""抓 Project Gutenberg 哲学书架全文（公版，英文）。

覆盖：柏拉图、苏格拉底（经柏拉图）、尼采、康德、叔本华、黑格尔、
亚里士多德、马可·奥勒留、爱比克泰德、笛卡尔、休谟、斯宾诺莎、卢梭…
**不含萨特**（1905–1980，版权未到期）。

下载量估计：哲学书架约 100–130 本，纯文本合计 30–60 MB → 约 10–20M token。
这是给 `philosophy_zh` 桶补的**英文原典**部分（用来撑论证结构，
中文古籍要靠另外的源）。
"""
from __future__ import annotations

import pathlib
import re
import urllib.request

OUT = pathlib.Path("/root/autodl-tmp/dl/philosophy")
OUT.mkdir(parents=True, exist_ok=True)

SHELVES = {
    "philosophy": "https://www.gutenberg.org/ebooks/bookshelf/60",
    "ancient": "https://www.gutenberg.org/ebooks/bookshelf/59",
    "ethics": "https://www.gutenberg.org/ebooks/bookshelf/61",
}
UA = {"User-Agent": "Mozilla/5.0 (research corpus build)"}


def get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ebook_ids(url: str) -> list[int]:
    try:
        html = get(url).decode("utf-8", "replace")
    except Exception as exc:
        print(f"  书架取失败 {type(exc).__name__}")
        return []
    ids = sorted({int(x) for x in re.findall(r"/ebooks/(\d+)", html)})
    return ids


ids: set[int] = set()
for name, url in SHELVES.items():
    got = ebook_ids(url)
    print(f"  {name}: {len(got)} 本")
    ids.update(got)

print(f"\n合计去重 {len(ids)} 本")

ok = fail = 0
for i, eid in enumerate(sorted(ids), 1):
    dst = OUT / f"pg{eid}.txt"
    if dst.is_file() and dst.stat().st_size > 2000:
        ok += 1
        continue
    #: 依次试两个已知路径（Gutenberg 老书用 files/，新书用 cache/epub/）
    for url in (f"https://www.gutenberg.org/cache/epub/{eid}/pg{eid}.txt",
                f"https://www.gutenberg.org/files/{eid}/{eid}-0.txt",
                f"https://www.gutenberg.org/files/{eid}/{eid}.txt"):
        try:
            data = get(url)
            if len(data) > 2000:
                dst.write_bytes(data)
                ok += 1
                break
        except Exception:
            continue
    else:
        fail += 1
    if i % 20 == 0:
        print(f"  进度 {i}/{len(ids)} · 成功 {ok} · 失败 {fail}", flush=True)

total = sum(p.stat().st_size for p in OUT.glob("*.txt"))
print(f"\n下载完成：{ok} 本成功 · {fail} 本失败 · 合计 {total/1e6:.1f} MB → {OUT}")
