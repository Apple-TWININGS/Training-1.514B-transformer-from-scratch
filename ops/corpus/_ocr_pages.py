#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""单本 PDF 的 OCR（**按页拆并行**）：一本几千页的书也能吃满多核。

为什么按页拆而不是按书拆
------------------------
`_ocr_run_local.py` 是一个进程吃一本书 —— 单本 900 页的书只能用一个核，浪费 15 个。
这里把一个 PDF 的页区间切成 N 段，各段一个进程，最后按页序拼回去，
所以单本能跑满 8–10 核。

产物
----
    <out_dir>/<书名>.txt      按页顺序拼接（页间空行）
    <out_dir>/<书名>.pages.json  每页字数，供质量核查（哪一页是空的/乱码）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from multiprocessing import Pool

DPI = 150


def _workers_init() -> None:
    pass


def ocr_range(args: tuple[str, int, int, str]) -> tuple[int, list[str], list[int]]:
    """扫 [lo, hi]（1-based，闭区间），返回 (lo, 文本列表, 每页字数列表)。"""
    pdf, lo, hi, dpi = args
    import numpy as np  # noqa: PLC0415
    import pymupdf as fitz  # noqa: PLC0415
    from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

    ocr = RapidOCR()
    doc = fitz.open(pdf)
    texts, lens = [], []
    for pno in range(lo, hi + 1):
        try:
            pix = doc[pno - 1].get_pixmap(dpi=dpi)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                arr = arr[:, :, :3]
        except Exception:
            texts.append("")
            lens.append(0)
            continue
        try:
            res, _ = ocr(arr)
        except Exception:
            res = None
        t = "\n".join(x[1] for x in res) if res else ""
        texts.append(t)
        lens.append(len("".join(t.split())))
    doc.close()
    return lo, texts, lens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--dpi", type=int, default=DPI)
    ap.add_argument("--pages", default="", help="只扫指定页区间，如 1-100（默认全本）")
    args = ap.parse_args()

    import pymupdf as fitz  # noqa: PLC0415

    pdf = pathlib.Path(args.pdf)
    outd = pathlib.Path(args.out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf)
    total = doc.page_count
    doc.close()
    if args.pages:
        a, b = args.pages.split("-")
        first, last = int(a), int(b)
    else:
        first, last = 1, total
    n = last - first + 1
    chunk = max(1, n // args.workers)
    tasks = []
    for i in range(args.workers):
        lo = first + i * chunk
        hi = min(last, lo + chunk - 1) if i < args.workers - 1 else last
        if lo <= hi:
            tasks.append((str(pdf), lo, hi, args.dpi))

    print(f"{pdf.name}: {total} 页 · 扫 {first}-{last}（{n} 页）· {len(tasks)} 段并行", flush=True)
    t0 = time.time()
    results: dict[int, list[str]] = {}
    lens: dict[int, list[int]] = {}
    with Pool(len(tasks)) as pool:
        for k, (lo, texts, ln) in enumerate(pool.imap_unordered(ocr_range, tasks), 1):
            results[lo] = texts
            lens[lo] = ln
            done = sum(len(v) for v in results.values())
            el = time.time() - t0
            print(f"  段 {k}/{len(tasks)} 完成（起点 {lo}）· 累计 {done} 页 · "
                  f"{done / max(el, 1e-9) * 60:.1f} 页/分钟 · 已用 {el / 60:.1f} 分钟", flush=True)

    pages, plens = [], []
    for lo in sorted(results):
        pages.extend(results[lo])
        plens.extend(lens[lo])
    stem = pdf.stem[:120].replace("/", "_")
    (outd / f"{stem}.txt").write_text("\n\n".join(pages), encoding="utf-8")
    (outd / f"{stem}.pages.json").write_text(json.dumps(
        {"pdf": str(pdf), "pages": total, "scanned": n, "chars_per_page": plens,
         "chars": sum(plens)}, ensure_ascii=False), encoding="utf-8")
    el = time.time() - t0
    empty = sum(1 for x in plens if x < 20)
    print(f"完成 {n} 页 · {sum(plens):,} 字 · 空/极短页 {empty} · {el / 60:.1f} 分钟 "
          f"({n / max(el, 1e-9) * 60:.1f} 页/分钟)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
