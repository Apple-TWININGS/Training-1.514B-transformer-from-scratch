# -*- coding: utf-8 -*-
"""建 OSS/象屿知识库检索索引（BM25，纯本地，2026-11-18）

素材（只读，不改源库）：
  D:\\_oss_rules_txt\\*.txt              制度与培训的纯文本（最高价值）
  D:\\My Works\\OSS制度\\**\\*.pdf|docx   105 份制度
  D:\\象屿集团宪章（2025年修订）.pdf        文化权威原文

切块：优先按「第X条」切；没有编号的按段落切（30~400 字）。
输出：`ops/rag/index.json.gz`  —— {chunks:[{doc, article, text, tokens}], df:{}, avgdl, n}

用法：
  python ops/rag/build_index.py --out ops/rag/index.json.gz
  python ops/rag/search.py --q "招标 履约保证金" --top 3
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import pathlib
import re

import jieba

CN = re.compile(r"[\u4e00-\u9fff]")
SRC_DIRS = [
    pathlib.Path(r"D:\_oss_rules_txt"),
    pathlib.Path(r"D:\My Works\OSS制度"),
    pathlib.Path(r"D:\象屿集团宪章（2025年修订）.pdf"),
    pathlib.Path(r"D:\My Works\oss_compliance_hub\data\uploads\RKEF"),
    #: 2026-11-18 用户指定：象屿股份主要规章制度清单
    pathlib.Path(r"C:\Users\夜神月GSK\Documents\JD\象屿股份主要规章制度清单.docx"),

]
#: 建索引时排除的杂项（日志/清单/报告本身不是制度）
#: 试卷/测试/演讲稿是**题目**不是条文，混进索引会让「引用式」答出考试题（实测踩过）
SKIP_NAME = re.compile(r"(_report|manifest|试卷|测试|考试|演讲稿|\.log$)", re.I)


def extract(p: pathlib.Path) -> str:
    if p.suffix.lower() == ".pdf":
        import fitz
        with fitz.open(p) as d:
            return "".join(pg.get_text() for pg in d)
    if p.suffix.lower() == ".docx":
        import docx
        d = docx.Document(str(p))
        parts = [x.text for x in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" ".join(c.text for c in row.cells))
        return "\n".join(parts)
    if p.suffix.lower() == ".txt":
        for enc in ("utf-8", "utf-8-sig", "gb18030"):
            try:
                return p.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
    return ""


def clean(t: str) -> str:
    t = t.replace("\u3000", " ").replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n{2,}", "\n", t).strip()


def split_chunks(text: str) -> list[tuple[str, str]]:
    text = clean(text)
    pat = re.compile(r"(第[一二三四五六七八九十百零〇\d]{1,6}条)")
    parts = pat.split(text)
    out: list[tuple[str, str]] = []
    if len(parts) >= 3:
        for i in range(1, len(parts) - 1, 2):
            body = parts[i + 1].strip()
            if 20 <= len(body) <= 600:
                out.append((parts[i], body))
    if len(out) < 3:                       # 没条款编号：按段落
        for seg in re.split(r"\n\s*\n|\n", text):
            seg = seg.strip()
            if 30 <= len(seg) <= 500 and len(CN.findall(seg)) > 10:
                out.append(("", seg))
    return out


def tokenize(s: str) -> list[str]:
    return [w for w in jieba.lcut(s) if len(w.strip()) > 1 or CN.match(w)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ops/rag/index.json.gz")
    ap.add_argument("--min-chars", type=int, default=20)
    a = ap.parse_args()

    files: list[pathlib.Path] = []
    for s in SRC_DIRS:
        if not s.exists():
            continue
        files += [s] if s.is_file() else [p for p in s.rglob("*") if p.is_file()]
    files = [p for p in files if p.suffix.lower() in (".pdf", ".docx", ".txt") and not SKIP_NAME.search(p.name)]
    print(f"候选文件 {len(files)} 份")

    chunks, df = [], collections.Counter()
    total_len = 0
    for i, p in enumerate(files, 1):
        try:
            txt = extract(p)
        except Exception as ex:  # noqa: BLE001
            print(f"  ⚠️ {p.name}: {type(ex).__name__}")
            continue
        if len(CN.findall(txt)) < 60:
            continue
        doc = re.sub(r"^(《|关于印发执行)|(》.*)$", "", p.stem).strip("《》 ")
        doc = p.stem.replace("《", "").replace("》", "")[:40]
        for art, body in split_chunks(txt):
            toks = tokenize(body)
            if len(toks) < 5:
                continue
            chunks.append({"doc": doc, "article": art, "text": body, "tokens": toks})
            total_len += len(toks)
            for w in set(toks):
                df[w] += 1
        if i % 20 == 0:
            print(f"  [{i}/{len(files)}] 已切 {len(chunks)} 块", flush=True)

    data = {"n": len(chunks), "avgdl": total_len / max(1, len(chunks)),
            "df": dict(df), "chunks": chunks}
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(f"\n索引完成：{len(chunks)} 块 · 词表 {len(df)} · 平均长度 {data['avgdl']:.1f}")
    print(f"→ {out}（{out.stat().st_size/1024/1024:.1f} MB）")


if __name__ == "__main__":
    main()
