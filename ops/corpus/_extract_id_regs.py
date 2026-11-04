"""41 份印尼法规 PDF → 按 Pasal 切条 → 结构化 JSONL（RAG 与 SFT 共用底座）。

为什么要按 Pasal 切
-------------------
印尼法规的标准结构是 `BAB`（章）→ `Pasal`（条）→ 款项。中文员工真正要问的是
「XX 号法规第 N 条怎么规定的」，所以**条**是最小可引用单位，也是 RAG 的召回粒度。

输出
----
`id_regs.jsonl` 每行一条法规条文：
  {citation, year, bab, pasal, text_id, chars, source_pdf, page}

    py _extract_id_regs.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import pymupdf

PASAL = re.compile(r"^\s*Pasal\s+(\d+[A-Z]?)\s*$", re.M)
BAB = re.compile(r"^\s*BAB\s+([IVXLC]+)\b(.*)$", re.M)
#: 非条文文档（taxflash 这类分析文章）的小标题
HEAD = re.compile(r"^\s*(?:\d+\.\s|\d+\)\s|[（(][一二三四五六七八九十\d]+[)）]|"
                  r"BAB\s+[IVXLC]+|[A-Z][A-Za-z ]{2,40}:)", re.M)
MAX_ONE = 2500          #: 单条超过这个长度就按小标题再切


def split_long(text: str) -> list[str]:
    """把超长块按小标题切开；没有小标题就按空行合并到 ~900 字。"""
    marks = [m.start() for m in HEAD.finditer(text)]
    if len(marks) >= 2:
        bounds = marks + [len(text)]
        segs = [text[bounds[i]:bounds[i + 1]].strip() for i in range(len(bounds) - 1)]
        return [s for s in segs if s]
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, cur = [], []
    for p in paras:
        cur.append(p)
        if len("\n".join(cur)) >= 900:
            out.append("\n".join(cur))
            cur = []
    if cur:
        out.append("\n".join(cur))
    return out


def pdf_pages(p: pathlib.Path) -> list[tuple[int, str]]:
    doc = pymupdf.open(str(p))
    out = []
    for i in range(doc.page_count):
        t = doc[i].get_text()
        if t.strip():
            out.append((i + 1, t))
    doc.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\My Works\oss_corpus\id_regulations")
    ap.add_argument("--out", default=r"D:\_work\id_regs")
    ap.add_argument("--min-chars", type=int, default=80)
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    n_pdf = 0
    for p in sorted(src.rglob("*.pdf")):
        rel = p.relative_to(src)
        year = rel.parts[0] if rel.parts[0].isdigit() else "?"
        citation = re.sub(r"_\d{4}$", "", p.stem).replace("_", " ")
        pages = pdf_pages(p)
        if not pages:
            continue
        n_pdf += 1
        #: 全文拼起来（页间加标记，切条后再回填页码）
        buf = []
        page_of = []          #: 每个字符属于哪一页
        for pno, t in pages:
            buf.append(t)
            page_of += [pno] * len(t)
            buf.append("\n")
            page_of.append(pno)
        full = "".join(buf)

        #: 按 Pasal 切
        marks = list(PASAL.finditer(full))
        if not marks:
            #: 非条文文档（taxflash 等）→ 按小标题切
            for k, seg in enumerate(split_long(full.strip()), 1):
                if len(seg) < a.min_chars:
                    continue
                rows.append({"citation": citation, "year": year, "bab": "",
                             "pasal": f"§{k}", "text_id": seg[:MAX_ONE],
                             "chars": len(seg), "source_pdf": str(rel),
                             "page": pages[0][0]})
            continue
        #: 章号跟随
        babs = [(m.start(), m.group(0).strip()) for m in BAB.finditer(full)]
        for i, m in enumerate(marks):
            start = m.start()
            end = marks[i + 1].start() if i + 1 < len(marks) else len(full)
            body = full[start:end].strip()
            if len(body) < a.min_chars:
                continue
            bab = ""
            for pos, name in babs:
                if pos < start:
                    bab = name
                else:
                    break
            #: 超长条文/附则再切一层，避免 7000 字一条
            pieces = [(m.group(1), body)] if len(body) <= MAX_ONE else \
                     [(f"{m.group(1)}-{j}", s) for j, s in enumerate(split_long(body), 1)]
            for pasal, seg in pieces:
                rows.append({
                    "citation": citation, "year": year, "bab": bab[:60],
                    "pasal": pasal, "text_id": seg[:MAX_ONE],
                    "chars": len(seg), "source_pdf": str(rel),
                    "page": page_of[min(start, len(page_of) - 1)],
                })

    outp = out / "id_regs.jsonl"
    with open(outp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    #: 统计
    by_reg: dict[str, int] = {}
    for r in rows:
        by_reg[r["citation"]] = by_reg.get(r["citation"], 0) + 1
    chars = sum(r["chars"] for r in rows)
    print(f"处理 {n_pdf} 份 PDF → {len(rows):,} 条条文 · {chars:,} 字符")
    print(f"  平均每条 {chars/max(len(rows),1):.0f} 字符")
    print(f"  条文最多的法规:")
    for k, v in sorted(by_reg.items(), key=lambda x: -x[1])[:8]:
        print(f"    {k[:44]:46s} {v} 条")
    print(f"→ {outp} ({outp.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
