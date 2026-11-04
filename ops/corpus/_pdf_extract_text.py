# -*- coding: utf-8 -*-
"""把有文字层的 PDF 批量抽成 txt（按 _pdf_split.csv 的 kind=text）

输出 E:\\BaiduNetdiskDownload\\_语料_20261027\\_txt_from_pdf\\
只抽文字层，不做 OCR；页面拼接保留分页符 \\n\\n。
"""
import csv
import pathlib
import re

import pymupdf

ROOT = pathlib.Path(r"E:\BaiduNetdiskDownload\_语料_20261027")
CSV = ROOT / "_pdf_split.csv"
OUT = ROOT / "_txt_from_pdf"
OUT.mkdir(exist_ok=True)
WS = re.compile(r"[ \t\u00a0]+")


def clean(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = WS.sub(" ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    todo = [r for r in rows if r["kind"] == "text"]
    print(f"{len(todo)} 本有文字层", flush=True)
    ok = fail = 0
    for k, r in enumerate(todo, 1):
        p = pathlib.Path(r["path"])
        dst = OUT / (p.stem[:120] + ".txt")
        if dst.exists() and dst.stat().st_size > 1000:
            ok += 1
            continue
        try:
            d = pymupdf.open(p)
            parts = [clean(pg.get_text()) for pg in d]
            d.close()
            txt = "\n\n".join(x for x in parts if x)
            if len(txt) < 2000:
                fail += 1
                continue
            dst.write_text(txt, encoding="utf-8")
            ok += 1
        except Exception:  # noqa: BLE001
            fail += 1
        if k % 50 == 0:
            print(f"  {k}/{len(todo)} ok={ok} fail={fail}", flush=True)
    print(f"完成 ok={ok} fail={fail} → {OUT}", flush=True)


if __name__ == "__main__":
    main()
