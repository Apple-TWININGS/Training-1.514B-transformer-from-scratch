#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""删掉 `_txt_from_pdf/` 里被判为噪声的 397 份文本（用户 2026-10-31 批准）。

为什么可以删
------------
体检结果（`E:\\_transfer\\_txt_from_pdf_audit.csv`）：506 份里只有 109 份干净，
其余 397 份是广告（200）、中文占比 <25% 的表格/目录（184）、整页重复（34）、太短（23）。
用户判断一致：「很多 txt from pdf 有很多噪声」，且原始书**百度网盘有备份**。

顺带：这些 txt 对应的 PDF 早前已按「已有 txt 就删 PDF」的规则删过一轮，
所以这里只需删 txt；若有残留 PDF 也一并清掉。

用法
----
    python ops/corpus/_delete_noisy_txt.py --confirm
"""
from __future__ import annotations

import argparse
import csv
import pathlib

AUDIT = pathlib.Path(r"E:\_transfer\_txt_from_pdf_audit.csv")
TXTDIR = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027\_txt_from_pdf")
ROOT = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
LOG = pathlib.Path(r"E:\_transfer\_delete_noisy_txt.log")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(AUDIT, encoding="utf-8-sig")) if r["verdict"] == "drop"]
    print(f"待删 txt {len(rows)} 份（{'真删' if args.confirm else '演练'}）")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG, "a", encoding="utf-8")
    freed = 0
    gone_txt = gone_pdf = 0
    for r in rows:
        t = TXTDIR / (r["book"] + ".txt")
        if t.is_file() and TXTDIR in t.parents:
            sz = t.stat().st_size
            if args.confirm:
                t.unlink()
            freed += sz
            gone_txt += 1
        # 对应 PDF 若还在，也删（同 stem）
        for pdf in ROOT.rglob(t.stem + ".pdf"):
            if ROOT in pdf.parents:
                sz = pdf.stat().st_size
                if args.confirm:
                    try:
                        pdf.unlink()
                        log.write(f"PDF {pdf}\n")
                    except OSError:
                        continue
                freed += sz
                gone_pdf += 1
    log.close()
    print(f"  删除 txt {gone_txt} 份 · PDF {gone_pdf} 份 · 释放 {freed / 1e6:.1f} MB")
    keep = [r for r in csv.DictReader(open(AUDIT, encoding="utf-8-sig")) if r["verdict"] == "keep"]
    print(f"  保留 {len(keep)} 份干净文本（清单见 CSV 的 verdict=keep）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
