# -*- coding: utf-8 -*-
"""本地三批高质量小料 → 退火/SFT 用的 jsonl.gz（不用下载）

  anneal_zh     E:\\B站专栏 自己整理\\**\\*.md  +  xuetangx\\docs\\*.md
  anneal_math   D:\\数学\\**\\*.md

规则：去空白后 ≥300 字符；归一化后 blake2b-64 精确去重；排除 _files 目录里的网页碎片。
"""
import gzip
import hashlib
import json
import pathlib
import re

OUT = pathlib.Path(r"D:\my_projects\_stage_anneal")
OUT.mkdir(exist_ok=True)
WS = re.compile(r"[ \t\u00a0]+")
NL = re.compile(r"\n{3,}")


def norm(t):
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = WS.sub(" ", t)
    return NL.sub("\n\n", t).strip()


def build(name, roots, min_chars=300):
    seen, docs, skip = set(), [], 0
    for root in roots:
        root = pathlib.Path(root)
        if not root.exists():
            print(f"  缺 {root}")
            continue
        for p in root.rglob("*.md"):
            #: 网页抓取残留的 _files 目录不要
            if "_files" in p.parts or ".下载" in p.parts:
                skip += 1
                continue
            try:
                t = norm(p.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                skip += 1
                continue
            if len(t) < min_chars:
                skip += 1
                continue
            h = hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()
            if h in seen:
                skip += 1
                continue
            seen.add(h)
            docs.append({"source": f"{name}:{p.as_posix()}", "text": t})
    out = OUT / f"{name}.jsonl.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    chars = sum(len(d["text"]) for d in docs)
    print(f"{name:12s} docs={len(docs):5d} skip={skip:5d} chars={chars:,} "
          f"gz={out.stat().st_size/1e6:.2f} MB")
    return len(docs), chars


if __name__ == "__main__":
    build("anneal_zh", [r"E:\B站专栏 自己整理",
                        r"D:\Users\wangx37\Desktop\JL\xuetangx\docs"])
    build("anneal_math", [r"D:\数学"])
