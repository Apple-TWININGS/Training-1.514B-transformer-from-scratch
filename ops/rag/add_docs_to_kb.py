# -*- coding: utf-8 -*-
"""把制度 docx 按「条」切块并入个人资料库索引（2026-11-19）

为什么：现在 gk 里只有 7 条摘要，问「第四十四条怎么规定」只能答摘要。
按条入库后，检索层能引用原文条款。

用法：
    python ops/rag/add_docs_to_kb.py "C:\\制度任务\\xxx.docx" [...]
    python ops/rag/add_docs_to_kb.py --rebuild-check
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
IDX = ROOT / "ops/rag/kb_index.json.gz"

spec = importlib.util.spec_from_file_location("bkb", ROOT / "ops/rag/build_kb_index.py")
bkb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bkb)
tokenize = bkb.tokenize


def docx_texts(path: pathlib.Path) -> list[str]:
    from docx import Document
    d = Document(str(path))
    out = []
    for p in d.paragraphs:
        t = p.text.strip()
        if t:
            out.append(t)
    for tb in d.tables:
        for row in tb.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                out.append(" | ".join(cells))
    return out


ART = re.compile(r"^(第[一二三四五六七八九十百零〇0-9]+条)")


def split_by_article(lines: list[str]) -> list[tuple[str, str]]:
    """返回 [(条号或章节, 正文)]。"""
    chunks: list[tuple[str, str]] = []
    cur_key, buf = "", []
    for ln in lines:
        m = ART.match(ln)
        if m:
            if buf:
                chunks.append((cur_key, "\n".join(buf)))
            cur_key, buf = m.group(1), [ln]
        else:
            buf.append(ln)
    if buf:
        chunks.append((cur_key, "\n".join(buf)))
    #: 太碎的合并到上一块
    merged: list[tuple[str, str]] = []
    for k, t in chunks:
        if merged and len(t) < 60:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n" + t)
        else:
            merged.append((k, t))
    return merged


def main(argv: list[str]) -> int:
    files = [pathlib.Path(a) for a in argv if not a.startswith("--")]
    if not files:
        print("用法: add_docs_to_kb.py <docx...>")
        return 2

    raw = json.loads(gzip.open(IDX, "rt", encoding="utf-8").read())
    chunks = raw["chunks"]
    df = raw["df"]
    before = len(chunks)

    for f in files:
        if not f.exists():
            print("跳过（不存在）:", f)
            continue
        title = f.stem
        parts = split_by_article(docx_texts(f))
        for key, text in parts:
            seg = f"【{title}】{key}\n{text}"
            toks = tokenize(seg)
            if len(toks) < 5:
                continue
            chunks.append({"doc": title, "article": key, "text": seg,
                           "tokens": toks, "path": str(f)})
            for w in set(toks):
                df[w] = df.get(w, 0) + 1
        print(f"  {title}: {len(parts)} 块")

    n = len(chunks)
    avgdl = sum(len(c["tokens"]) for c in chunks) / max(n, 1)
    out = {"n": n, "avgdl": avgdl, "df": df, "chunks": chunks}
    IDX.write_text("", encoding="utf-8")  # 占位，避免写一半
    with gzip.open(IDX, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"索引 {before} → {n} 块 · avgdl {avgdl:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
