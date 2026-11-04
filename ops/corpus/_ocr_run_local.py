#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""本机批量 OCR：计算机 + 物理那 382 本（PDF 在 E 盘，只能在有盘的机器上扫）。

为什么在这台机器跑
------------------
PDF 在 `E:\\BaiduNetdiskDownload`（本机磁盘）。051/002 是云机，上行只有 0.15 MB/s，
传 66k 页的 PDF 不现实；worker 那台在局域网、但用户说「几小时一本，很慢」。
所以用本机 16 核开 8 个进程跑（rapidocr 是 CPU 推理，单进程单页约 1.0–1.8 s）。

产物
----
    E:\\BaiduNetdiskDownload\\_语料_20261027\\_txt_ocr_cs_phys\\<name>.txt
    D:\\_ocr_cs_phys.log
已完成（txt 存在且 > 200 字节）的书会跳过 —— 中断可续跑。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from multiprocessing import Pool

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
TODO = pathlib.Path(r"D:\_ocr_todo_cs_phys.tsv")
OUTDIR = BASE / "_txt_ocr_cs_phys"
LOG = pathlib.Path(r"D:\_ocr_cs_phys.log")


def log(m: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def ocr_one(args: tuple[str, int, int, str]) -> dict:
    rel, page_from, page_to, outdir = args
    src = BASE / rel
    dst = pathlib.Path(outdir) / (src.stem[:120].replace("/", "_") + ".txt")
    if dst.is_file() and dst.stat().st_size > 200:
        return {"rel": rel, "skip": True, "pages": 0, "chars": dst.stat().st_size}

    import numpy as np  # noqa: PLC0415
    import pymupdf as fitz  # noqa: PLC0415
    from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

    ocr = RapidOCR()
    t0 = time.time()
    parts, n = [], 0
    try:
        doc = fitz.open(src)
    except Exception as e:  # noqa: BLE001
        return {"rel": rel, "error": f"{type(e).__name__}: {e}", "pages": 0, "chars": 0}
    total = doc.page_count
    lo, hi = max(1, page_from), min(total, page_to if page_to > 0 else total)
    for pno in range(lo, hi + 1):
        try:
            pix = doc[pno - 1].get_pixmap(dpi=150)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            if pix.n == 4:
                arr = arr[:, :, :3]
        except Exception:
            continue
        try:
            res, _ = ocr(arr)
        except Exception:
            res = None
        if res:
            parts.append("\n".join(x[1] for x in res))
        n += 1
    doc.close()
    txt = "\n\n".join(parts)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(txt, encoding="utf-8")
    return {"rel": rel, "pages": n, "total": total, "chars": len(txt),
            "sec": round(time.time() - t0, 1), "skip": False}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0,
                    help="每本只扫前 N 页（0=全本）")
    args = ap.parse_args()

    rows = []
    for ln in TODO.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rel, pages, cat = ln.split("\t")
        rows.append((rel, 1, int(args.sample) if args.sample else int(pages), str(OUTDIR)))
    if args.limit:
        rows = rows[:args.limit]
    OUTDIR.mkdir(parents=True, exist_ok=True)
    log(f"待扫 {len(rows)} 本 · {args.workers} 进程 · dpi {args.dpi} · "
        f"{'每本前 ' + str(args.sample) + ' 页' if args.sample else '整本'}")

    done_pages = done_books = failed = 0
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(ocr_one, rows), 1):
            if r.get("skip"):
                continue
            if r.get("error"):
                failed += 1
                log(f"  [{i}/{len(rows)}] 失败 {r['rel'][:50]}: {r['error']}")
                continue
            done_books += 1
            done_pages += r["pages"]
            if i % 5 == 0 or i == len(rows):
                el = time.time() - t0
                rate = done_pages / max(el, 1)
                log(f"  [{i}/{len(rows)}] {r['rel'][:34]} {r['pages']}页 "
                    f"{r['chars']}字 · 累计 {done_books} 本 {done_pages} 页 "
                    f"{rate:.1f} 页/s 剩约 {(len(rows) - i) * 170 / max(rate, 0.1) / 60:.0f} 分钟")
    log(f"完成：{done_books} 本 / {done_pages} 页 / 失败 {failed} · "
        f"{(time.time() - t0) / 60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
