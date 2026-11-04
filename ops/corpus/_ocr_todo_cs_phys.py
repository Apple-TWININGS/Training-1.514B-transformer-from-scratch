#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""算出「计算机 + 物理」还有哪些 PDF 没 OCR 过，并给出可直接喂给 OCR 的清单。

为什么要算而不是直接扫
----------------------
E 盘书库 1791 本 PDF，之前的 OCR 任务表只有 **1038 本**（A 档全书扫 + B 档每 12 页取 3 页），
剩下的书从来没进过队列。用户 2026-10-30 要求「扫计算机和物理，E 盘应该还有好多」，
所以这里：
    全集   = `_pdf_split.csv` 里所有 PDF
    已做   = `_ocr_upload.json` 的 725 条（已 OCR 并上传）
    排除   = `_claimed.csv`（已被别的机器认领、正在扫的）
    目标   = 全集 ∩ {计算机, 物理} − 已做 − 排除

产物
----
    D:\\_ocr_todo_cs_phys.tsv    path \t pages \t category
    docs/sft/../_ocr_todo_stats.md  说明
"""
from __future__ import annotations

import csv
import json
import pathlib
import re

BASE = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
SPLIT = BASE / "_pdf_split.csv"
WORKLIST = BASE / "_ocr_worklist.csv"
CLAIMED = BASE / "_claimed.csv"
DONE = pathlib.Path(r"D:\my_projects\_dsh_gpu\_ocr_upload.json")
OUT = pathlib.Path(r"D:\_ocr_todo_cs_phys.tsv")

CATS = {
    "计算机": r"计算机|数据结构|算法|操作系统|编译原理|计算机网络|数据库|体系结构|计网|CSAPP|编程|Python|C\+\+|Java|机器学习|深度学习|人工智能|LLM|大模型",
    "物理": r"物理|力学|热学|光学|电磁|量子|统计物理|固体物理|天体|相对论|场论",
}


def cat_of(s: str) -> str | None:
    for name, pat in CATS.items():
        if re.search(pat, s, re.I):
            return name
    return None


def main() -> int:
    split = {r["path"]: int(float(r.get("pages") or 0))
             for r in csv.DictReader(open(SPLIT, encoding="utf-8-sig", errors="replace"))}
    done = {d["rel"].replace("\\", "/") for d in json.loads(DONE.read_text(encoding="utf-8"))}
    done_names = {p.split("/")[-1] for p in done}
    claimed = set()
    if CLAIMED.is_file():
        for ln in CLAIMED.read_text(encoding="utf-8", errors="replace").splitlines():
            t = ln.strip().split("\t")[0].strip()
            if t and not t.startswith("#"):
                claimed.add(t.lower())

    rows = []
    for p, pages in split.items():
        rel = p.replace("\\", "/")
        c = cat_of(rel)
        if not c:
            continue
        name = rel.split("/")[-1]
        if rel in done or name in done_names:
            continue
        if any(cl in name.lower() for cl in claimed):
            continue
        rows.append((rel, pages, c))
    rows.sort(key=lambda r: (r[2], -r[1]))

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        for rel, pages, c in rows:
            f.write(f"{rel}\t{pages}\t{c}\n")

    by = {}
    for rel, pages, c in rows:
        d = by.setdefault(c, {"books": 0, "pages": 0})
        d["books"] += 1
        d["pages"] += pages
    print(f"待扫 {len(rows)} 本 → {OUT}")
    for c, d in by.items():
        print(f"  {c}: {d['books']} 本 / {d['pages']:,} 页")
    print(f"  合计 {sum(d['pages'] for d in by.values()):,} 页")
    print(f"\n已做过 {len(done)} 本；认领排除 {len(claimed)} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
