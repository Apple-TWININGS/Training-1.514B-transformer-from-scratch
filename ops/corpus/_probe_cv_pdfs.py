#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""探 D视觉 那 3 本：有没有文本层、每页多少字（决定「直接抽」还是「OCR」）。

判据（逐页）
    去空白后中文字符数 ≥ 80 → 该页有文本层，直接抽（公式、上下标、编号都是原生的，精度最高）
    否则 → 该页当图片走 OCR（这页通常是扫描页/插图页/公式截图）
"""
from __future__ import annotations

import pathlib

ROOT = pathlib.Path(r"E:\BaiduNetdiskDownload\_要转MD\D视觉")


def main() -> int:
    import pymupdf as fitz

    for p in sorted(ROOT.glob("*.pdf")):
        doc = fitz.open(p)
        n = doc.page_count
        text_pages = 0
        chars = 0
        sample = []
        for i in range(n):
            t = doc[i].get_text("text") or ""
            c = len("".join(t.split()))
            chars += c
            if c >= 80:
                text_pages += 1
            if i < 5:
                sample.append(c)
        print(f"{p.name[:44]:<46} {n:>4} 页 · 有文本层 {text_pages:>4} "
              f"({text_pages / max(n,1):.1%}) · {chars:,} 字 · 前 5 页字数 {sample}")
        doc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
