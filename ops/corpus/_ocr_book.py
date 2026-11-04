#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""OCR 一本书（或一本里缺文字层的页）：pymupdf 抽页 → rapidocr 识别 → 写 .txt。

为什么这么写
------------
* 051 上装的是 `rapidocr-onnxruntime`（**CPU ONNX**），GPU 帮不上忙，
  所以要靠**多进程**吃满核：每本书一个进程，`_ocr_pipeline.sh` 负责并发排队。
* 已经**有文字层的页直接抽文本，不再 OCR**（省 80% 时间）——物理/数学书里大量是数字原生。
* 单页失败不中断整本；识别结果按页拼接，页间加 `\\n\\n`。

用法
----
    python _ocr_book.py <input.pdf> <out.txt> [--min-chars 50] [--dpi 200]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("out")
    ap.add_argument("--min-chars", type=int, default=50)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--max-pages", type=int, default=0)
    a = ap.parse_args()

    import pymupdf as fitz
    from rapidocr_onnxruntime import RapidOCR

    src = pathlib.Path(a.pdf)
    doc = fitz.open(src)
    n = doc.page_count if not a.max_pages else min(doc.page_count, a.max_pages)
    ocr = RapidOCR()
    parts: list[str] = []
    text_pages = ocr_pages = fail_pages = 0
    t0 = time.time()
    for i in range(n):
        page = doc[i]
        txt = (page.get_text("text") or "").strip()
        if len(txt) >= a.min_chars:
            parts.append(txt)
            text_pages += 1
            continue
        try:
            pix = page.get_pixmap(dpi=a.dpi)
            img = pix.tobytes("png")
            res, _ = ocr(img)
            got = "\n".join(x[1] for x in (res or []))
            parts.append(got)
            ocr_pages += 1
        except Exception as e:  # noqa: BLE001
            fail_pages += 1
            parts.append("")
    doc.close()
    body = "\n\n".join(p for p in parts if p.strip())
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    el = time.time() - t0
    print(f"{src.name}: {n} 页 · 文字层 {text_pages} · OCR {ocr_pages} · 失败 {fail_pages}"
          f" · {len(body):,} 字 · {el / max(n, 1):.2f}s/页 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
