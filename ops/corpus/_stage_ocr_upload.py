#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「要 OCR 的书」拉到同一个文件夹，方便整体上传到 A800 机器。

关键：用**硬链接**（同一块盘上不占额外空间）——E 盘的 PDF 硬链到 E:\\_ocr_upload\\，
复制 20 GB 的书不会多占 20 GB，也不用等拷贝。

命名：`NNNN_<原文件名>`，前缀序号保证不重名；同时写 `manifest.csv`
（序号 / 新文件名 / 原路径 / 页数 / 类别），OCR 完按序号对回去就行。

用法
----
    python ops/corpus/_stage_ocr_upload.py                    # 382 本待扫 + 2 本 CV
    python ops/corpus/_stage_ocr_upload.py --only top10       # 只拉今天那 10 本
"""
from __future__ import annotations

import argparse
import csv
import os
import pathlib
import shutil

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
TODO = pathlib.Path(r"D:\_ocr_todo_cs_phys.tsv")
TOP10 = pathlib.Path(r"D:\_ocr_10books.tsv")
CV_DIR = pathlib.Path(r"E:\BaiduNetdiskDownload\_要转MD\D视觉")
CV_BOOKS = ["计算机视觉.pdf", "计算机图形学原理及实践——C语言描述  （原书第2版）.pdf"]
DEST = pathlib.Path(r"E:\_ocr_upload")


def resolve(rel: str) -> pathlib.Path | None:
    p = pathlib.Path(rel) if rel[1:3] == ":/" else BASE / rel
    return p if p.is_file() else None


def link_or_copy(src: pathlib.Path, dst: pathlib.Path) -> str:
    if dst.exists():
        return "已存在"
    try:
        os.link(src, dst)          # 同盘硬链接：0 拷贝、0 额外空间
        return "硬链接"
    except OSError:
        shutil.copy2(src, dst)     # 跨盘才退化成拷贝
        return "拷贝"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=["all", "top10"])
    args = ap.parse_args()

    rows = []
    if args.only == "top10":
        for ln in TOP10.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rel, pages, cat = ln.split("\t")
                rows.append((rel, int(pages), cat))
    else:
        for ln in TODO.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rel, pages, cat = ln.split("\t")
                rows.append((rel, int(pages), cat))
        for name in CV_BOOKS:
            p = CV_DIR / name
            if p.is_file():
                rows.append((str(p), 0, "视觉"))

    DEST.mkdir(parents=True, exist_ok=True)
    manifest = []
    total = 0
    linked = copied = missing = 0
    for i, (rel, pages, cat) in enumerate(rows, 1):
        src = resolve(rel)
        if src is None:
            missing += 1
            continue
        safe = "".join(ch if ch not in '<>:"/\\|?*' else "_" for ch in src.name)
        dst = DEST / f"{i:04d}_{safe}"
        how = link_or_copy(src, dst)
        if how == "硬链接":
            linked += 1
        elif how == "拷贝":
            copied += 1
        total += src.stat().st_size
        manifest.append([i, dst.name, str(src), pages, cat, how])

    with open(DEST / "manifest.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["no", "file", "source", "pages", "category", "how"])
        w.writerows(manifest)

    print(f"目标目录 {DEST}")
    print(f"  共 {len(manifest)} 本 · {total / 1e9:.2f} GB · 硬链接 {linked} / 拷贝 {copied} / 缺 {missing}")
    print(f"  清单 {DEST / 'manifest.csv'}")
    free = shutil.disk_usage(DEST).free
    print(f"  E 盘剩余 {free / 1e9:.1f} GB（硬链接不占空间）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
