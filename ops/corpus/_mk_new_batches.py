# -*- coding: utf-8 -*-
"""把本地两批新料打成 jsonl.gz（给 019 编码）

  book_cs         E:\\BaiduNetdiskDownload\\_要转MD\\MD\\**\\*.md   （教材章节）
  humanities_en   D:\\my_projects\\_stage_humanities\\gutenberg_raw\\*.txt（Gutenberg 正文）
"""
import gzip
import json
import pathlib
import re

OUT = pathlib.Path(r"D:\my_projects\_stage_new")
OUT.mkdir(exist_ok=True)
START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.S | re.I)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.S | re.I)


def strip_boiler(t: str) -> str:
    m = START.search(t)
    if m:
        t = t[m.end():]
    m = END.search(t)
    if m:
        t = t[:m.start()]
    return t.strip()


def build(name, files, min_chars=500, transform=None):
    docs, seen = [], set()
    for p in files:
        try:
            t = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if transform:
            t = transform(t)
        t = t.strip()
        if len(t) < min_chars or t in seen:
            continue
        seen.add(t)
        docs.append({"source": f"{name}:{p.stem}", "text": t})
    out = OUT / f"{name}.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    chars = sum(len(d["text"]) for d in docs)
    print(f"{name:14s} docs={len(docs):5d} chars={chars:12,d} gz={out.stat().st_size/1e6:7.2f} MB")


if __name__ == "__main__":
    md = sorted(pathlib.Path(r"E:\BaiduNetdiskDownload\_要转MD\MD").rglob("*.md"))
    build("book_cs", md)
    gt = sorted(pathlib.Path(r"D:\my_projects\_stage_humanities\gutenberg_raw").glob("*.txt"))
    build("humanities_en", gt, transform=strip_boiler)
