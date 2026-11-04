#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""抽 12 本「页数太少被删掉」的书，把**第一页文字**打出来，给用户看看到底是什么。

用户 2026-10-31：「就是有几页的我建议全都删了，你可以打开看一眼是什么，都是低质量的网络资料」
所以这里把被删样本的首页正文（和有些扫描件的可提取文字）打出来，确认判据没杀错。
"""
from __future__ import annotations

import csv
import pathlib

DROPS = pathlib.Path(r"E:\_transfer\books_drop.csv")


def main() -> int:
    import pymupdf as fitz

    rows = list(csv.DictReader(open(DROPS, encoding="utf-8-sig")))
    rows.sort(key=lambda r: int(r["pages"]) if r["pages"].isdigit() else 0)
    print(f"被删 {len(rows)} 本，抽 12 本看内容：\n")
    for r in rows[:12]:
        p = pathlib.Path(r["source"])
        snippet = "(读不出文字，纯图)"
        try:
            doc = fitz.open(p)
            txt = ""
            for i in range(min(2, doc.page_count)):
                txt += doc[i].get_text("text") or ""
            doc.close()
            txt = " ".join(txt.split())
            if txt:
                snippet = txt[:150]
        except Exception as e:  # noqa: BLE001
            snippet = f"(打不开 {type(e).__name__})"
        print(f"[{r['pages']:>3} 页 · {p.stat().st_size / 1e6:5.1f} MB] {p.name[:52]}")
        print(f"    {snippet}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
