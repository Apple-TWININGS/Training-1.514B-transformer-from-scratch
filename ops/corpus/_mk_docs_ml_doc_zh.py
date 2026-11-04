# -*- coding: utf-8 -*-
"""把 58 个 PDF 抽出来的 md 切成「页」级 doc，写成 jsonl.gz（给 019 编码用）。

切法：`extract_pdf.py` 用 `\n\n---\n\n` 拼页，所以**按它切**就是页边界。
过滤：去空白后 < 40 字符的（目录行、页眉残留）不要。
"""
from __future__ import annotations

import gzip
import json
import pathlib
import sys

BASE = pathlib.Path(r"D:\my_projects\_pdf_md")
OUT = pathlib.Path(r"D:\my_projects\_stage_ml_doc_zh.jsonl.gz")
MIN_CHARS = 40
SEP = "\n\n---\n\n"

docs = []
skipped = 0
files = 0
for p in sorted(BASE.glob("*.md")):
    if p.name.startswith("_"):
        continue
    files += 1
    text = p.read_text(encoding="utf-8", errors="replace")
    pages = text.split(SEP)
    for i, pg in enumerate(pages):
        pg = pg.strip()
        if len(pg) < MIN_CHARS:
            skipped += 1
            continue
        docs.append({"source": f"pdf:{p.stem}#p{i+1}", "text": pg})

with gzip.open(OUT, "wt", encoding="utf-8") as f:
    for d in docs:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

chars = sum(len(d["text"]) for d in docs)
print(f"files={files} docs={len(docs)} skipped_short={skipped} chars={chars:,}")
print("→", OUT, round(OUT.stat().st_size / 1e6, 2), "MB")
