# -*- coding: utf-8 -*-
"""上传文件入库（2026-11-18）

用途：演示时把用户上传的文档（README/制度/笔记）加入资料库，之后可以按段落检索回答。

设计：
  · 落地文件：`ops/rag/kb_upload.jsonl`（一行一个块：{doc, text, tokens}）
  · 索引文件：`ops/rag/kb_upload_index.json.gz`（每次入库后重建，块数少、几秒完成）
  · 检索：`search.py` 支持同时查两个索引（内置资料库 + 上传库）

用法：
  python ops/rag/ingest.py --name "README.en.md" --file D:\\tmp\\README.en.md
  python ops/rag/ingest.py --name "临时笔记" --text "……"
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import pathlib
import re

import jieba

HERE = pathlib.Path(__file__).parent
STORE = HERE / "kb_upload.jsonl"
INDEX = HERE / "kb_upload_index.json.gz"
CN = re.compile(r"[\u4e00-\u9fff]")


def _tokenize(s: str) -> list[str]:
    return [w for w in jieba.lcut(s) if len(w.strip()) > 1 or CN.match(w)]


def _chunks(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    parts = re.split(r"\n\s*\n|\n(?=#)", text)
    out = []
    for seg in parts:
        seg = seg.strip()
        if len(seg) < 20 and len(CN.findall(seg)) < 10:
            continue
        if len(seg) > 700:
            for i in range(0, len(seg), 600):
                piece = seg[i:i + 600].strip()
                if len(piece) > 20:
                    out.append(piece)
        else:
            out.append(seg)
    return out


def add_document(name: str, text: str) -> int:
    """把一份文档切块写进上传库，返回块数。"""
    chunks = _chunks(text)
    if not chunks:
        return 0
    with STORE.open("a", encoding="utf-8") as f:
        for seg in chunks:
            f.write(json.dumps({"doc": name[:60], "article": "", "text": seg,
                                "tokens": _tokenize(seg), "path": name}, ensure_ascii=False) + "\n")
    rebuild()
    return len(chunks)


def rebuild() -> int:
    """从 jsonl 重建上传库索引。"""
    rows = []
    if STORE.exists():
        for line in STORE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
    df = collections.Counter()
    total = 0
    for r in rows:
        total += len(r["tokens"])
        for w in set(r["tokens"]):
            df[w] += 1
    data = {"n": len(rows), "avgdl": total / max(1, len(rows)), "df": dict(df), "chunks": rows}
    with gzip.open(INDEX, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--file", default="")
    ap.add_argument("--text", default="")
    a = ap.parse_args()
    text = a.text
    if a.file:
        p = pathlib.Path(a.file)
        suf = p.suffix.lower()
        if suf == ".pdf":
            import fitz
            with fitz.open(p) as d:
                text = "".join(pg.get_text() for pg in d)
        elif suf == ".docx":
            import docx
            d = docx.Document(str(p))
            text = "\n".join(x.text for x in d.paragraphs)
        else:
            text = p.read_text(encoding="utf-8", errors="ignore")
    n = add_document(a.name, text)
    print(f"入库 {a.name}：{n} 块 · 上传库共 {rebuild()} 块")


if __name__ == "__main__":
    main()
