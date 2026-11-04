# -*- coding: utf-8 -*-
"""下载 Project Gutenberg 英文名著正文 → jsonl.gz（世界名著 / 英文高质量）

做法：
  ① 拉 pg_catalog.csv（官方目录，约 60 MB）
  ② 筛 language=en + Type=Text 的条目
  ③ 按下载量（Download Count）排序取前 N 本
  ④ 每本抓 https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt
  ⑤ 去掉 Gutenberg 头尾（*** START/END OF ... ***），合并成一篇
  ⑥ 写 humanities_en_gutenberg.jsonl.gz

不断点续传（网络断了重跑会跳过已下载的）。
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import pathlib
import re
import time
import ssl
import urllib.request

#: 本机有 TLS 中间代理（自签证书）→ 这批发公版文本，关掉校验
CTX = ssl._create_unverified_context()

OUT = pathlib.Path(r"D:\my_projects\_stage_humanities")
OUT.mkdir(exist_ok=True)
RAW = OUT / "gutenberg_raw"
RAW.mkdir(exist_ok=True)
CAT = OUT / "pg_catalog.csv"
URL_CAT = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.S | re.I)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.S | re.I)


def strip_boiler(t: str) -> str:
    m = START.search(t)
    if m:
        t = t[m.end():]
    m = END.search(t)
    if m:
        t = t[:m.start()]
    return t.strip()


def main(n=2000):
    if not CAT.exists():
        print("拉目录…", flush=True)
        CTX and CAT.write_bytes(urllib.request.urlopen(URL_CAT, context=CTX, timeout=120).read())
    rows = []
    with open(CAT, encoding="utf-8", errors="replace", newline="") as f:
        for r in csv.DictReader(f):
            if (r.get("Language") or "") != "en":
                continue
            if (r.get("Type") or "").lower() != "text":
                continue
            try:
                dc = int(r.get("Download Count") or 0)
            except ValueError:
                dc = 0
            rows.append((dc, r["Text#"], r.get("Title", "")[:80], r.get("Authors", "")[:60]))
    rows.sort(reverse=True)
    print(f"英文文本 {len(rows):,} 条，取前 {n}", flush=True)
    docs = []
    for k, (dc, tid, title, author) in enumerate(rows[:n]):
        p = RAW / f"{tid}.txt"
        if not p.exists():
            try:
                with urllib.request.urlopen(
                        f"https://www.gutenberg.org/cache/epub/{tid}/pg{tid}.txt",
                        timeout=60, context=CTX) as r:
                    p.write_bytes(r.read())
            except Exception as e:  # noqa: BLE001
                print(f"  ✗ {tid} {title[:30]}: {e}", flush=True)
                continue
        t = strip_boiler(p.read_text(encoding="utf-8", errors="replace"))
        if len(t) < 2000:
            continue
        docs.append({"source": f"gutenberg:{tid}", "title": title, "author": author, "text": t})
        if (k + 1) % 100 == 0:
            el = time.time()
            print(f"  {k+1}/{n} · docs={len(docs)}", flush=True)
    out = OUT / "humanities_en_gutenberg.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    chars = sum(len(d["text"]) for d in docs)
    print(f"完成 {len(docs)} 本 · {chars:,} 字符 · {out.stat().st_size/1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
