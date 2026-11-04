#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「有文字层」的书**直接抽文本**，不进 OCR。

为什么必须先抽出来
------------------
审计发现 183 本里有 **67 本带文字层**（前 5 页 ≥300 字）。这些书如果送去 OCR，
公式、上下标、代码会被识别成一堆乱码；直接 `pymupdf` 抽文本反而是原生精度。

产出
----
    E:\\_transfer\\textlayer_txt\\<书名>.txt    每本一个纯文本
    E:\\_transfer\\textlayer_txt\\_index.csv   书名/页数/字符数
"""
from __future__ import annotations

import csv
import pathlib

AUDIT = pathlib.Path(r"E:\_transfer\books_audit.csv")
OUT = pathlib.Path(r"E:\_transfer\textlayer_txt")


def main() -> int:
    import pymupdf as fitz

    rows = [r for r in csv.DictReader(open(AUDIT, encoding="utf-8-sig"))
            if r["verdict"] == "text_layer"]
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for r in rows:
        src = pathlib.Path(r["source"])
        if not src.is_file():
            continue
        try:
            doc = fitz.open(src)
            pages = [doc[i].get_text("text") or "" for i in range(doc.page_count)]
            doc.close()
        except Exception as e:  # noqa: BLE001
            print(f"  跳过 {src.name[:40]}（{type(e).__name__}）")
            continue
        text = "\n\n".join(p.strip() for p in pages if p.strip())
        dst = OUT / (src.stem[:100] + ".txt")
        dst.write_text(text, encoding="utf-8")
        index.append([src.stem, len(pages), len(text), str(dst)])
        print(f"  {len(pages):>4} 页 · {len(text):>9,} 字  {src.name[:50]}")

    with open(OUT / "_index.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["book", "pages", "chars", "txt"])
        w.writerows(index)
    total = sum(i[2] for i in index)
    print(f"\n{len(index)} 本 · {total:,} 字 ≈ {total / 1.6 / 1e6:.2f}M token → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
