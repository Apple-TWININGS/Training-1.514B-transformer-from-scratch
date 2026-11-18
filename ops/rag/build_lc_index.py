# -*- coding: utf-8 -*-
"""建 LeetCode 题解索引（一个问题一块，2026-11-18）

来源：docs/Python C++/LeetCode Hot 100 C++ 题解.md（62KB，115 个标题）
做法：按「#题号 题名」切块，每块含题名 + 题目 + 代码；检索命中就整块返回。
输出：ops/rag/lc_index.json.gz

用法：
  python ops/rag/build_lc_index.py
  python ops/rag/search.py --index ops/rag/lc_index.json.gz --q "两数之和" --top 2
"""
from __future__ import annotations

import collections
import gzip
import json
import pathlib
import re

import jieba

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "docs" / "Python C++" / "LeetCode Hot 100 C++ 题解.md"
OUT = pathlib.Path(__file__).with_name("lc_index.json.gz")
CN = re.compile(r"[\u4e00-\u9fff]")

#: 行首形如 「#1 两数之和」「### #49 字母异位词分组」「1. 两数之和」
HEAD = re.compile(r"^\s*#{0,4}\s*#?(\d{1,4})[\.\s]+(.{2,40})$")


def tokenize(s: str) -> list[str]:
    return [w for w in jieba.lcut(s) if len(w.strip()) > 1 or CN.match(w)]


def main() -> None:
    text = SRC.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    sections: list[tuple[str, str, list[str]]] = []   # (title, body, toks)
    cur_title, cur_body = "", []
    def flush():
        if cur_title and len(CN.findall(" ".join(cur_body))) >= 8:
            body = "\n".join(cur_body).strip()
            sections.append((cur_title, body, tokenize(cur_title + "\n" + body)))
    for ln in lines:
        m = HEAD.match(ln)
        if m and len(m.group(2)) >= 2 and not ln.strip().startswith("```"):
            flush()
            cur_title = f"#{m.group(1)} {m.group(2).strip()}"
            cur_body = []
        else:
            cur_body.append(ln)
    flush()

    chunks, df, total = [], collections.Counter(), 0
    for title, body, toks in sections:
        if len(toks) < 8:
            continue
        chunks.append({"doc": "LeetCode Hot 100", "article": title, "text": body[:1200],
                       "tokens": toks, "path": title})
        total += len(toks)
        for w in set(toks):
            df[w] += 1
    data = {"n": len(chunks), "avgdl": total / max(1, len(chunks)), "df": dict(df), "chunks": chunks}
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"题解块 {len(chunks)} 个 → {OUT}（{OUT.stat().st_size/1024:.0f} KB）")
    for c in chunks[:3]:
        print("  ", c["article"], "·", len(c["text"]), "字")


if __name__ == "__main__":
    main()
