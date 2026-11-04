"""按书号分片的 OCR —— 多机并行时避免重复劳动。

    python _ocr_shard.py --root <书目录> --csv <_pdf_split.csv> --shard 1 --of 3 --maxpages 20

分片规则：按 CSV 里「需 OCR 的行号」取 `i % of == shard`。三台机器分别跑 0/3、1/3、2/3，
合起来正好是全集，且**互不重叠**。输出统一写 `<root>/_txt_ocr/<书名>.txt`，
已存在且大于 200 字节的自动跳过（可重复执行、可续跑）。
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import re
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--csv", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--maxpages", type=int, default=20)
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args()

    root = pathlib.Path(a.root)
    csv_p = pathlib.Path(a.csv) if a.csv else (root / "_pdf_split.csv")
    outd = root / "_txt_ocr"
    outd.mkdir(parents=True, exist_ok=True)

    import pymupdf as fitz
    from rapidocr_onnxruntime import RapidOCR

    rows = [r for r in csv.DictReader(open(csv_p, encoding="utf-8-sig", errors="replace"))
            if r.get("kind") != "text"]
    mine = [r for i, r in enumerate(rows) if i % a.of == a.shard]
    print(f"[shard {a.shard}/{a.of}] 全集 {len(rows)} 本 · 本片 {len(mine)} 本 · "
          f"每本上限 {a.maxpages} 页", flush=True)

    ocr = RapidOCR()
    done = skip = fail = 0
    pages_done = 0
    t0 = time.time()
    for i, r in enumerate(mine, 1):
        old = r.get("path") or ""
        m = re.split(r"_语料_20261027[\\/]", old, maxsplit=1)
        rel = m[1] if len(m) > 1 else pathlib.Path(old).name
        pdf = root / rel
        dst = outd / (pdf.stem + ".txt")
        if dst.exists() and dst.stat().st_size > 200:
            skip += 1
            continue
        if not pdf.exists():
            fail += 1
            print(f"  [{i}/{len(mine)}] 缺 {rel}", flush=True)
            continue
        try:
            doc = fitz.open(pdf)
            n = min(a.maxpages, doc.page_count) if a.maxpages else doc.page_count
            parts = []
            for pno in range(n):
                pix = doc[pno].get_pixmap(dpi=a.dpi)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n)
                res, _ = ocr(arr)
                if res:
                    parts.append("\n".join(x[1] for x in res))
            doc.close()
            txt = "\n\n".join(parts)
            dst.write_text(txt, encoding="utf-8")
            done += 1
            pages_done += n
            el = time.time() - t0
            rate = pages_done / max(el, 1)
            print(f"  [{i}/{len(mine)}] {pdf.stem[:26]:26s} {n:3d} 页 {len(txt):6d} 字 "
                  f"| ok {done} skip {skip} fail {fail} | {rate:.2f} 页/s | {el/60:.1f} min",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"  [{i}/{len(mine)}] ❌ {pdf.stem[:26]} {type(e).__name__}: "
                  f"{str(e)[:70]}", flush=True)
    print(f"[shard {a.shard}/{a.of}] 结束 ok={done} skip={skip} fail={fail} "
          f"pages={pages_done} {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
