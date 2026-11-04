# -*- coding: utf-8 -*-
"""E 盘 PDF 分流：有文字层 / 需 OCR

抽样 5 页算“每页字符数”，>=120 视为有文字层（可直接抽），否则送 OCR。
输出 E:\\BaiduNetdiskDownload\\_语料_20261027\\_pdf_split.csv
"""
import csv
import pathlib
import sys

import pymupdf

ROOTS = [
    pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027"),
]
OUT = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_pdf_split.csv")


def probe(p: pathlib.Path):
    try:
        d = pymupdf.open(p)
    except Exception as e:  # noqa: BLE001
        return None, f"openfail:{type(e).__name__}"
    n = len(d)
    if n == 0:
        d.close()
        return None, "empty"
    idx = [0, n // 4, n // 2, 3 * n // 4, n - 1]
    total = 0
    for i in idx:
        try:
            total += len(d[i].get_text().strip())
        except Exception:
            pass
    pages = len(idx)
    d.close()
    per = total / pages
    return (n, round(per, 1)), ("text" if per >= 120 else "ocr")


def main():
    rows = []
    for root in ROOTS:
        if not root.exists():
            continue
        for p in root.rglob("*.pdf"):
            info, kind = probe(p)
            if info is None:
                rows.append([str(p), 0, 0, kind])
                continue
            rows.append([str(p), info[0], info[1], kind])
            if len(rows) % 200 == 0:
                print(f"{len(rows)} 个…", flush=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["path", "pages", "chars_per_page", "kind"])
        w.writerows(rows)
    text = sum(1 for r in rows if r[3] == "text")
    ocr = sum(1 for r in rows if r[3] == "ocr")
    bad = len(rows) - text - ocr
    print(f"总计 {len(rows)} · 有文字层 {text} · 需OCR {ocr} · 打不开 {bad}")


if __name__ == "__main__":
    main()
