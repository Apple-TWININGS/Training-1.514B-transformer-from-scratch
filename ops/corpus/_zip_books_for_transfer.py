#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把「要给外部 Agent 扫的书」打成一个**能打开的**压缩包。

为什么不用 tar.exe / Compress-Archive
------------------------------------
* `tar.exe`（Windows 自带的是 bsdtar）吃 `-T list` 时把 UTF-8 路径按 wchar 处理，
  中文目录直接 `Can't convert a path to a wchar_t string`（2026-10-31 04:10 实测）；
* `Compress-Archive` 对十几个 GB 会慢到不可用，且中文路径偶发失败。
所以用 Python 的 `zipfile` + **ZIP_STORED（不压缩）**：PDF 本来就压缩过，再压只浪费时间；
zipfile 原生处理 Unicode 路径，且自动启用 zip64（>4 GB 也没问题）。

产物
----
    D:\\_transfer\\books_ocr_362.zip        书（约 15 GB，未压缩存放）
    D:\\_transfer\\books_ocr_362.manifest.csv  序号/包内路径/原路径/页数/类别
"""
from __future__ import annotations

import csv
import pathlib
import sys
import time
import zipfile

LIST = pathlib.Path(r"E:\_transfer\books_list.txt")
TODO = pathlib.Path(r"D:\_ocr\handoff\todo_cs_phys.tsv")
OUT = pathlib.Path(r"E:\_transfer\books_ocr_362.zip")
MANIFEST = pathlib.Path(r"E:\_transfer\books_ocr_362.manifest.csv")
E_ROOT = pathlib.Path("E:/")


def main() -> int:
    if not LIST.is_file():
        #: 上次的清单被删了，这里从 todo tsv 现场重建（绝对路径）
        base = pathlib.Path(r"E:\\BaiduNetdiskDownload\\_语料_20261027")
        lines = []
        for ln in TODO.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rel = ln.split(chr(9))[0]
            p2 = pathlib.Path(rel) if rel[1:3] == ":/" else base / rel
            if p2.is_file():
                lines.append(str(p2.relative_to(pathlib.Path("E:/"))))
        LIST.parent.mkdir(parents=True, exist_ok=True)
        LIST.write_text(chr(10).join(lines), encoding="utf-8")
    rels = [ln.strip() for ln in LIST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    meta = {}
    for ln in TODO.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rel, pages, cat = ln.rstrip("\n").split("\t")
        meta[pathlib.Path(rel).name] = (pages, cat)

    if OUT.exists():
        OUT.unlink()
    rows = []
    total = 0
    t0 = time.time()
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for i, rel in enumerate(rels, 1):
            src = E_ROOT / rel
            if not src.is_file():
                continue
            arc = f"{i:04d}_{src.name}"
            z.write(src, arcname=arc)
            total += src.stat().st_size
            pages, cat = meta.get(src.name, ("", ""))
            rows.append([i, arc, str(src), pages, cat])
            if i % 20 == 0 or i == len(rels):
                el = time.time() - t0
                print(f"  {i}/{len(rels)} · {total / 1e9:.2f} GB · "
                      f"{total / 1e6 / max(el, 1e-9):.1f} MB/s", flush=True)

    with open(MANIFEST, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["no", "zip_path", "source", "pages", "category"])
        w.writerows(rows)
    print(f"完成 {len(rows)} 本 · {total / 1e9:.2f} GB → {OUT}")
    print(f"清单 {MANIFEST}")
    print(f"包大小 {OUT.stat().st_size / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
