"""核实「已视觉转写的 6 本」与 OCR 队列有没有重叠。"""
from __future__ import annotations

import csv
import pathlib

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
full = list(csv.DictReader(open(BASE / "_pdf_split.csv", encoding="utf-8-sig", errors="replace")))
ocr = list(csv.DictReader(open(BASE / "_ocr_worklist.csv", encoding="utf-8-sig", errors="replace")))
print(f"全量书目 {len(full)} 本 · OCR 队列 {len(ocr)} 本 · 有文字层 {len(full)-len(ocr)} 本\n")

KEYS = ["离散数学及其应用", "深入理解计算机系统", "算法导论",
        "AI-Foundations", "神经网络与机器学习", "Computational-Complexity"]
for k in KEYS:
    in_ocr = [r for r in ocr if k.lower() in r["title"].lower()]
    in_full = [r for r in full if k.lower() in pathlib.Path(r["path"]).stem.lower()]
    kinds = sorted({r.get("kind", "?") for r in in_full})
    print(f"{k:26s} OCR队列 {len(in_ocr)} · 全量 {len(in_full)} · kind={kinds}")
    for r in in_full[:2]:
        print(f"      {pathlib.Path(r['path']).stem[:66]}")
