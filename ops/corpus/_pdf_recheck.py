"""复核：被判为「需 OCR」的书，到底有没有文字层。

CSV 的 kind 是拿「每页 ≥120 字」判的，会误伤两类：
  ① 扫描件本身自带 OCR 文字层（有字，只是排版乱）→ 不该再 OCR
  ② 字体是 CID/子集，pymupdf 抽不出字但实际是电子版 → 也不该 OCR
这里对每本抽前若干页，看**抽得出的字符数**，给出「真需要 OCR」的名单。

输出：E:\\BaiduNetdiskDownload\\_语料_20261027\\_ocr_recheck.csv
     列：path,kind,books_pages,probe_pages,chars_total,chars_per_page,verdict
"""
from __future__ import annotations

import csv
import pathlib
import time

import pymupdf as fitz

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
CSV = BASE / "_pdf_split.csv"
OUT = BASE / "_ocr_recheck.csv"
PROBE = 5          #: 每本抽查页数
TEXT_OK = 80       #: 平均每页 >=80 字视为「有文字层，不用 OCR」


def main():
    rows = [r for r in csv.DictReader(open(CSV, encoding="utf-8-sig", errors="replace"))
            if r.get("kind") != "text"]
    print(f"被判需 OCR: {len(rows)} 本 · 每本抽查 {PROBE} 页")
    t0 = time.time()
    res = []
    for i, r in enumerate(rows, 1):
        p = pathlib.Path(r["path"])
        verdict = "?"
        chars = 0
        probe = 0
        pages = 0
        if not p.exists():
            verdict = "missing"
        else:
            try:
                doc = fitz.open(p)
                pages = doc.page_count
                probe = min(PROBE, pages)
                for pno in range(probe):
                    chars += len(doc[pno].get_text().strip())
                doc.close()
                cpp = chars / max(probe, 1)
                #: 有字且分布均匀 → 电子版；零星几个字符多半是页码/水印 → 仍需 OCR
                verdict = "text_layer" if cpp >= TEXT_OK else "need_ocr"
            except Exception as e:  # noqa: BLE001
                verdict = f"err:{type(e).__name__}"
        res.append({"path": r["path"], "kind": r.get("kind", ""), "total_pages": pages,
                    "probe_pages": probe, "chars": chars,
                    "chars_per_page": round(chars / max(probe, 1), 1), "verdict": verdict})
        if i % 100 == 0 or i == len(rows):
            print(f"  [{i}/{len(rows)}] {time.time()-t0:.0f}s · 当前判定 {verdict}", flush=True)

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)

    from collections import Counter
    c = Counter(x["verdict"] for x in res)
    print("\n=== 判定分布 ===")
    for k, v in c.most_common():
        print(f"  {k:14s} {v:5d} 本")
    tl = [x for x in res if x["verdict"] == "text_layer"]
    no = [x for x in res if x["verdict"] == "need_ocr"]
    print(f"\n有文字层（可跳过 OCR）: {len(tl)} 本 · "
          f"合计 {sum(x['total_pages'] for x in tl):,} 页")
    print(f"确实需要 OCR       : {len(no)} 本 · "
          f"合计 {sum(x['total_pages'] for x in no):,} 页")
    if no:
        cap20 = sum(min(x["total_pages"], 20) for x in no)
        print(f"按每本 20 页上限      : {cap20:,} 页 · 约 {cap20*2.5/3600:.1f} 小时（2.5 s/页）")
    print(f"\n写出 {OUT} · {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
