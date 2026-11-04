#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""补删审计表里因**书名截断到 60 字**而没匹配上的那批噪声 txt（用户 2026-10-31 批准）。

背景
----
`_delete_noisy_txt.py` 用 `books_audit` 的 `book` 字段（截断到 60 字）拼文件名，
所以 397 条里只删掉 369 条。这里改成**前缀匹配**：拿审计表里 verdict=drop 的前 40 字，
去 `_txt_from_pdf/` 里找同名开头且判定也是 drop 的文件删掉；不是 drop 的绝不碰。
"""
from __future__ import annotations

import csv
import pathlib

AUDIT = pathlib.Path(r"E:\_transfer\_txt_from_pdf_audit.csv")
TXTDIR = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_txt_from_pdf")


def main() -> int:
    rows = [r for r in csv.DictReader(open(AUDIT, encoding="utf-8-sig"))]
    drop_prefixes = [r["book"][:40] for r in rows if r["verdict"] == "drop"]
    keep_prefixes = [r["book"][:40] for r in rows if r["verdict"] == "keep"]
    print(f"审计：drop {len(drop_prefixes)} · keep {len(keep_prefixes)}")
    gone = freed = 0
    leftover = []
    for t in sorted(TXTDIR.glob("*.txt")):
        name = t.name
        if any(name.startswith(k) for k in keep_prefixes):
            continue
        if any(name.startswith(p) for p in drop_prefixes):
            sz = t.stat().st_size
            t.unlink()
            gone += 1
            freed += sz
        else:
            leftover.append(name)
    print(f"补删 {gone} 份 · {freed / 1e6:.1f} MB")
    print(f"目录剩余 txt {len(list(TXTDIR.glob('*.txt')))} 份（应 ≈ 109 份 keep）")
    if leftover:
        print(f"仍未匹配 {len(leftover)} 份，例如：{leftover[:3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
