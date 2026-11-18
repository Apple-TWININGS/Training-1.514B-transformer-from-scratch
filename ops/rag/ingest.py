# -*- coding: utf-8 -*-
"""临时资料库：按会话隔离 + TTL + 可清空（2026-11-18）

用户担心：上传的文件进库会「污染」正式语料。
做法：
  · 每个块带 `session`（浏览器会话 id）与 `ts`（入库时间）
  · 检索时只把「正式库 + 当前会话的上传块」放进来，别的会话看不到
  · 每条会话最多 300 块；超过 6 小时的块在下次入库时自动清掉
  · 提供 purge(session) 一键清空
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import pathlib
import re
import time

import jieba

HERE = pathlib.Path(__file__).parent
STORE = HERE / "kb_upload.jsonl"
INDEX = HERE / "kb_upload_index.json.gz"
CN = re.compile(r"[\u4e00-\u9fff]")
MAX_PER_SESSION = 300
TTL_HOURS = 6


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


def _read_rows() -> list[dict]:
    rows = []
    if STORE.exists():
        for line in STORE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:  # noqa: BLE001
                continue
    return rows


def _write_rows(rows: list[dict]) -> None:
    with STORE.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cleanup(rows: list[dict] | None = None) -> list[dict]:
    """清掉过期块，并把每个会话裁到上限。"""
    rows = rows if rows is not None else _read_rows()
    now = time.time()
    rows = [r for r in rows if now - float(r.get("ts") or 0) <= TTL_HOURS * 3600]
    by_sess = collections.defaultdict(list)
    for r in rows:
        by_sess[r.get("session") or ""].append(r)
    kept = []
    for sess, lst in by_sess.items():
        kept += lst[-MAX_PER_SESSION:]
    return kept


def add_document(name: str, text: str, session: str = "") -> int:
    """把一份文档切块写进临时库，返回块数。"""
    chunks = _chunks(text)
    if not chunks:
        return 0
    rows = cleanup()
    now = time.time()
    for seg in chunks:
        rows.append({"doc": name[:60], "article": "", "text": seg,
                     "tokens": _tokenize(seg), "path": name,
                     "session": session, "ts": now})
    _write_rows(cleanup(rows))
    rebuild()
    return len(chunks)


def purge(session: str = "") -> int:
    """清空某会话（session 为空则清空全部上传块）。"""
    rows = _read_rows()
    if session:
        keep = [r for r in rows if (r.get("session") or "") != session]
    else:
        keep = []
    removed = len(rows) - len(keep)
    _write_rows(keep)
    rebuild()
    return removed


def rebuild() -> int:
    rows = cleanup()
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
    ap.add_argument("--name", default="")
    ap.add_argument("--file", default="")
    ap.add_argument("--text", default="")
    ap.add_argument("--session", default="")
    ap.add_argument("--purge", action="store_true")
    a = ap.parse_args()
    if a.purge:
        print("已清空", purge(a.session), "块")
        return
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
    n = add_document(a.name or (a.file and pathlib.Path(a.file).name) or "上传文件", text, a.session)
    print(f"入库 {n} 块 · 临时库共 {rebuild()} 块")


if __name__ == "__main__":
    main()
