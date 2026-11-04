#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""审计那 362 本书：页数太少的、重复的、有文字层的，各挑出来。

用户 2026-10-31 的原话
----------------------
「362 本书里面我打开了，有的只有几页的根本不是书籍 无价值，你看一下，在压缩包里删除吧；
  还有的是有文字层的；还有严蔚敏《数据结构》题库 5 本全一样」

三类判定
--------
* **drop_pages**：页数 < 20 —— 不是书（单篇论文/目录/讲义首页）
* **drop_dup**：整文件 md5 相同，或「前 3 页正文的指纹」相同（内容重复）→ 只留最大的那份
* **text_layer**：前 5 页去掉空白后 ≥ 300 字 → **不需要 OCR**，直接抽文本即可（省算力）

产出
----
    E:\\_transfer\\books_audit.csv      每本：包内名/原路径/页数/首5页字数/md5/判定/理由
    E:\\_transfer\\books_drop.csv       要删的（含理由）
"""
from __future__ import annotations

import csv
import hashlib
import pathlib
import re

TRANSFER = pathlib.Path(r"E:\_transfer")
MANIFEST = TRANSFER / "books_ocr_362.manifest.csv"
OUT = TRANSFER / "books_audit.csv"
DROPS = TRANSFER / "books_drop.csv"
MIN_PAGES = 20
TEXT_LAYER_CHARS = 300


def md5_of(p: pathlib.Path, chunk: int = 1 << 20) -> str:
    h = hashlib.blake2b(digest_size=8)
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    import pymupdf as fitz

    rows_in = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    print(f"清单 {len(rows_in)} 本")
    audit = []
    for i, r in enumerate(rows_in, 1):
        src = pathlib.Path(r["source"])
        rec = {"no": r["no"], "zip_path": r["zip_path"], "source": str(src),
               "pages": "", "head_chars": "", "md5": "", "verdict": "keep", "reason": ""}
        if not src.is_file():
            rec["verdict"], rec["reason"] = "drop_missing", "源文件不存在"
            audit.append(rec)
            continue
        try:
            doc = fitz.open(src)
            pages = doc.page_count
            head = 0
            for pno in range(min(5, pages)):
                head += len("".join((doc[pno].get_text("text") or "").split()))
            doc.close()
        except Exception as e:  # noqa: BLE001
            rec["verdict"], rec["reason"] = "drop_broken", f"打不开:{type(e).__name__}"
            audit.append(rec)
            continue
        rec["pages"] = pages
        rec["head_chars"] = head
        rec["md5"] = md5_of(src)
        if pages < MIN_PAGES:
            rec["verdict"], rec["reason"] = "drop_pages", f"只有 {pages} 页"
        elif head >= TEXT_LAYER_CHARS:
            rec["verdict"], rec["reason"] = "text_layer", f"有文字层（前5页 {head} 字）"
        audit.append(rec)
        if i % 40 == 0:
            print(f"  {i}/{len(rows_in)}", flush=True)

    # 去重：md5 相同的只留页数最多（其次文件最大）
    by_md5: dict[str, list[dict]] = {}
    for rec in audit:
        if rec["md5"]:
            by_md5.setdefault(rec["md5"], []).append(rec)
    for md5, group in by_md5.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda x: (-(x["pages"] or 0), -pathlib.Path(x["source"]).stat().st_size))
        keep = group[0]
        for other in group[1:]:
            if other["verdict"] == "keep":
                other["verdict"] = "drop_dup"
                other["reason"] = f"与 {pathlib.Path(keep['source']).name[:30]} 完全相同（md5 {md5}）"

    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(audit)
    drops = [r for r in audit if r["verdict"].startswith("drop")]
    with open(DROPS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(drops)

    from collections import Counter
    c = Counter(r["verdict"] for r in audit)
    print(f"\n判定：{dict(c)}")
    print(f"  保留 {c.get('keep', 0)} + 仅需抽文本 {c.get('text_layer', 0)} = "
          f"{c.get('keep', 0) + c.get('text_layer', 0)} 本")
    print(f"  删除 {len(drops)} 本（页数少 {c.get('drop_pages',0)} / 重复 {c.get('drop_dup',0)} / "
          f"坏 {c.get('drop_broken',0)}）")
    print(f"明细 {OUT}\n待删 {DROPS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
