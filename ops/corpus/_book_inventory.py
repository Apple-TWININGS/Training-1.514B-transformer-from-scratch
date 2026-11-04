"""盘点本地书库（物理/数学/金融/视觉）：有多少 PDF、多少有文字层、能出多少 token。

为什么值得先做这个：v20 里数学 6.5%、书籍 0.2%，而「中文数理」几乎为 0
（上一轮审计：中文数理 <0.1%）。这 40 GB 物理/数学原版书正好补这一块，
而且**已经在盘上**，不用等下载。
"""
from __future__ import annotations

import csv
import pathlib
from collections import defaultdict

import pymupdf as fitz

ROOT = pathlib.Path(r"E:\BaiduNetdiskDownload")
SKIP = {"_语料_20261027", "_SFT_20261027"}   #: 这两个已经处理过
PROBE = 3
TEXT_OK = 80

rows = []
dirs = [d for d in ROOT.iterdir() if d.is_dir() and d.name not in SKIP]
print(f"扫描 {len(dirs)} 个目录 …")
for d in sorted(dirs):
    pdfs = list(d.rglob("*.pdf"))
    if not pdfs:
        continue
    text_ok = need_ocr = bad = 0
    pages_text = pages_ocr = 0
    chars = 0
    for p in pdfs:
        try:
            doc = fitz.open(p)
            n = doc.page_count
            probe = min(PROBE, n)
            c = sum(len(doc[k].get_text().strip()) for k in range(probe))
            doc.close()
            cpp = c / max(probe, 1)
            if cpp >= TEXT_OK:
                text_ok += 1
                pages_text += n
                chars += int(cpp * n)
            else:
                need_ocr += 1
                pages_ocr += n
        except Exception:  # noqa: BLE001
            bad += 1
    rows.append({"dir": d.name, "pdfs": len(pdfs), "text_layer": text_ok,
                 "need_ocr": need_ocr, "bad": bad, "pages_text": pages_text,
                 "pages_ocr": pages_ocr, "est_chars_text": chars})

rows.sort(key=lambda r: -(r["pages_text"] + r["pages_ocr"]))
print(f"\n{'目录':28s}{'PDF':>6s}{'有文字层':>9s}{'需OCR':>7s}{'有字页':>10s}{'需OCR页':>10s}")
tp = to = 0
tc = 0
for r in rows:
    if r["pdfs"] == 0:
        continue
    print(f"{r['dir'][:26]:28s}{r['pdfs']:6d}{r['text_layer']:9d}{r['need_ocr']:7d}"
          f"{r['pages_text']:10,d}{r['pages_ocr']:10,d}")
    tp += r["pages_text"]; to += r["pages_ocr"]; tc += r["est_chars_text"]

print(f"\n合计：有文字层 {tp:,} 页（可直接抽文本）· 需 OCR {to:,} 页")
print(f"有文字层的字符量约 {tc/1e6:.1f}M 字 ≈ {tc/2.2/1e6:.1f}M token"
      f"（按 2.2 字/token 估）")
if to:
    print(f"需 OCR 的页：每本 20 页上限的话另算；全量按 2.5 s/页 = {to*2.5/3600:.1f} 小时")
out = ROOT / "_book_inventory.csv"
with open(out, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print(f"\n写出 {out}")
