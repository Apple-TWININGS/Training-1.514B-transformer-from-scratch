#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""抽取本地内部语料（培训/制度/数学/深度学习）→ 清洗 → 去重 → 待入库的 txt。

用户 2026-11-01：
    D:\\周报及培训\\培训   （风险管理/内控/廉洁培训）
    D:\\My Works\\OSS制度   （公司制度）
    D:\\数学\\md
    D:\\深度学习

规则
----
* 支持 pdf/docx/pptx/xlsx/md/txt；mp4 跳过（无字幕）
* 清洗：去页眉页脚（复用 OCR 那套：页码/水印/重复短行）、合并硬换行
* 去重：正文前 200 字哈希
* 输出：每个来源一个目录，文件名安全化；末尾打印统计
"""
from __future__ import annotations

import hashlib
import pathlib
import re
import zipfile

OUT = pathlib.Path(r"E:\_internal_src")
SOURCES = {
    "xiangyu_train": pathlib.Path(r"D:\周报及培训\培训"),
    "oss_rules": pathlib.Path(r"D:\My Works\OSS制度"),
    "math_md": pathlib.Path(r"D:\数学\md"),
    "deep_learning": pathlib.Path(r"D:\深度学习"),
}
PAGE_NO = re.compile(r"^\s*(?:[-—–]?\s*\d{1,4}\s*[-—–]?|第\s*\d{1,4}\s*页)\s*$")
WATERMARK = re.compile(r"(微信公众号|扫码关注|内部资料|禁止外传|机密|Confidential|https?://)")
SENT_END = ("。", "！", "？", "；", "：", "”", "」", ".", "!", "?", ";")


def clean(raw: str) -> str:
    t = raw.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", t)
    lines = [ln.strip() for ln in t.split("\n")]
    lines = [ln for ln in lines if ln and not PAGE_NO.match(ln) and not WATERMARK.search(ln)]
    from collections import Counter
    c = Counter(ln for ln in lines if len(ln) <= 30)
    lines = [ln for ln in lines if not (len(ln) <= 30 and c[ln] >= 3)]
    merged: list[str] = []
    for ln in lines:
        if merged and merged[-1] and not merged[-1].endswith(SENT_END) and len(ln) > 8:
            merged[-1] += ln
        else:
            merged.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(x for x in merged if len(x) >= 8)).strip()


def pdf_text(p: pathlib.Path) -> str:
    import pymupdf as fitz
    d = fitz.open(p)
    t = "\n".join(d[i].get_text("text") or "" for i in range(d.page_count))
    d.close()
    return t


def ooxml_text(p: pathlib.Path) -> str:
    with zipfile.ZipFile(p) as z:
        parts = [n for n in z.namelist() if n.endswith(".xml") and ("document" in n or "slide" in n or "sheet" in n or "sharedStrings" in n)]
        t = " ".join(z.read(n).decode("utf-8", "ignore") for n in parts)
    return re.sub(r"<[^>]+>", " ", t)


def main() -> int:
    seen: set[str] = set()
    total_chars = kept = skipped = 0
    for name, root in SOURCES.items():
        if not root.is_dir():
            print(f"跳过（不存在）{name}: {root}")
            continue
        dst = OUT / name
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for f in sorted(root.rglob("*")):
            if not f.is_file():
                continue
            suf = f.suffix.lower()
            try:
                if suf == ".pdf":
                    raw = pdf_text(f)
                elif suf in (".docx", ".pptx", ".xlsx"):
                    raw = ooxml_text(f)
                elif suf in (".md", ".txt"):
                    raw = f.read_text(encoding="utf-8", errors="ignore")
                else:
                    continue
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            body = clean(raw)
            if len(body) < 200:
                skipped += 1
                continue
            key = hashlib.blake2b(body[:200].encode(), digest_size=8).hexdigest()
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            out_name = re.sub(r'[\\/:*?"<>|]', "_", f.stem)[:70] + ".txt"
            (dst / out_name).write_text(body, encoding="utf-8")
            total_chars += len(body)
            kept += 1
            n += 1
        print(f"  {name:<14}{n:>5} 份")
    print(f"\n合计 {kept} 份 · {total_chars:,} 字符 ≈ {total_chars / 1.6 / 1e6:.2f}M token"
          f" · 跳过 {skipped} → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
