# -*- coding: utf-8 -*-
"""建「个人资料库」检索索引（BM25，纯本地，2026-11-18）

语料：C:\\my_projects\\HTML（127 html + 17 md + 31 pdf + txt）
用途：回答「分布式训练是什么」「管综199 考什么」「LeetCode Hot 100 有哪些」这类
      资料型问题——检索到就引用原文段落并标注来源，不再让模型硬编。

切块：HTML 去标签后按段落切；md 按标题+段落；pdf 用 PyMuPDF。
输出：ops/rag/kb_index.json.gz

用法：
  python ops/rag/build_kb_index.py
  python ops/rag/search.py --index ops/rag/kb_index.json.gz --q "分布式训练" --top 3
"""
from __future__ import annotations

import collections
import gzip
import json
import pathlib
import re

import jieba

SRC = pathlib.Path(r"C:\my_projects\HTML")
OUT = pathlib.Path(__file__).with_name("kb_index.json.gz")
#: 2026-11-30：`工具/` 下是个人做的单页应用/UI demo（五道口租房、大厂120、计算器…），
#: 不是知识文档；老索引把它们当资料抽进 RAG，导致模型把页面文案当事实（"清华紫·玻璃面板"）。
#: 这里按目录排除，后续如需把某个工具页当资料，应单独放进 docs/ 而不是自动全收。
EXCLUDE_DIRS = {"工具"}
CN = re.compile(r"[\u4e00-\u9fff]")
TAG = re.compile(r"<script.*?</script>|<style.*?</style>", re.S | re.I)
HTMLTAG = re.compile(r"<[^>]+>")


def extract(p: pathlib.Path) -> str:
    suf = p.suffix.lower()
    if suf == ".html":
        raw = p.read_text(encoding="utf-8", errors="ignore")
        raw = TAG.sub(" ", raw)
        txt = HTMLTAG.sub("\n", raw)
        return re.sub(r"\n{2,}", "\n", txt)
    if suf in (".md", ".txt"):
        return p.read_text(encoding="utf-8", errors="ignore")
    if suf == ".pdf":
        import fitz
        with fitz.open(p) as d:
            return "".join(pg.get_text() for pg in d)
    return ""


def chunks_of(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    parts = re.split(r"\n\s*\n|\n(?=#)", text)
    out = []
    for seg in parts:
        seg = seg.strip()
        if len(CN.findall(seg)) < 20:
            continue
        if len(seg) > 700:
            for i in range(0, len(seg), 600):
                piece = seg[i:i + 600].strip()
                if len(CN.findall(piece)) >= 15:
                    out.append(piece)
        else:
            out.append(seg)
    return out


def tokenize(s: str) -> list[str]:
    return [w for w in jieba.lcut(s) if len(w.strip()) > 1 or CN.match(w)]


def main() -> None:
    files = [p for p in SRC.rglob("*")
             if p.suffix.lower() in (".html", ".md", ".txt", ".pdf")
             and not any(part in EXCLUDE_DIRS for part in p.relative_to(SRC).parts)]
    print(f"文件 {len(files)} 份")
    chunks, df, total = [], collections.Counter(), 0
    for i, p in enumerate(files, 1):
        try:
            txt = extract(p)
        except Exception as ex:  # noqa: BLE001
            print(f"  ⚠️ {p.name}: {type(ex).__name__}")
            continue
        title = p.stem[:40]
        for seg in chunks_of(txt):
            toks = tokenize(seg)
            if len(toks) < 8:
                continue
            chunks.append({"doc": title, "article": "", "text": seg, "tokens": toks,
                           "path": str(p.relative_to(SRC))})
            total += len(toks)
            for w in set(toks):
                df[w] += 1
        if i % 30 == 0:
            print(f"  [{i}/{len(files)}] {len(chunks)} 块", flush=True)

    data = {"n": len(chunks), "avgdl": total / max(1, len(chunks)), "df": dict(df), "chunks": chunks}
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"\n完成：{len(chunks)} 块 · 词表 {len(df)} · {OUT.stat().st_size/1024/1024:.1f} MB")


if __name__ == "__main__":
    main()
