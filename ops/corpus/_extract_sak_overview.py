"""把 KPMG《SAK Indonesia: An Overview》按编号章节切成语料，并入印尼法规表。

它替代不了 IAI 准则原文（付费），但能回答：
  · 印尼有哪些会计准则（PSAK / ISAK / SAK EP / SAK EMKM / SAK Syariah）
  · 每项准则覆盖什么、与 IFRS 怎么对应
  · 首次适用与过渡规定

    py _extract_sak_overview.py
"""
from __future__ import annotations

import json
import pathlib
import re

SRC = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\SAK-KPMG\id-sak-indonesia-an-overview.pdf")
OUT = pathlib.Path(r"D:\_work\id_regs\sak_overview.jsonl")
CITATION = "SAK Indonesia: An Overview (KPMG Siddharta, 2025)"
HEAD = re.compile(r"^\s*(\d+(?:\.\d+)*)\s*$", re.M)      #: 目录/正文里的编号标题
MIN, MAX = 200, 2500


def main() -> int:
    import pymupdf

    doc = pymupdf.open(str(SRC))
    pages = [(i + 1, doc[i].get_text()) for i in range(doc.page_count)]
    doc.close()
    full = "\n".join(t for _, t in pages)

    #: 去掉每页的版权页脚（重复行）
    from collections import Counter
    cnt = Counter()
    for line in full.splitlines():
        s = line.strip()
        if 10 <= len(s) <= 120:
            cnt[s] += 1
    boiler = {k for k, v in cnt.items() if v >= 8}
    kept, page_no = [], []
    for pno, t in pages:
        for line in t.splitlines():
            if line.strip() in boiler:
                continue
            kept.append(line)
            page_no.append(pno)
    text = "\n".join(kept)

    #: 按编号标题切（跳过目录页：前 3 页）
    body_start = 0
    marks = [(m.start(), m.group(1)) for m in HEAD.finditer(text)]
    rows = []
    if len(marks) < 3:
        segs = [("1", text)]
    else:
        segs = []
        for i, (pos, num) in enumerate(marks):
            end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
            segs.append((num, text[pos:end].strip()))

    for num, seg in segs:
        seg = re.sub(r"\n{3,}", "\n\n", seg).strip()
        if len(seg) < MIN:
            continue
        #: 超长再按空行合并
        parts = [seg] if len(seg) <= MAX else []
        if not parts:
            paras = [p.strip() for p in re.split(r"\n\s*\n", seg) if p.strip()]
            cur = []
            for p in paras:
                cur.append(p)
                if len("\n".join(cur)) >= 900:
                    parts.append("\n".join(cur))
                    cur = []
            if cur:
                parts.append("\n".join(cur))
        for j, piece in enumerate(parts, 1):
            rows.append({"citation": CITATION, "year": "2025", "bab": f"Section {num}",
                         "pasal": f"§{num}" + (f"-{j}" if len(parts) > 1 else ""),
                         "text_id": piece[:MAX], "chars": len(piece),
                         "source_pdf": SRC.name, "page": pages[0][0]})

    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = sorted(r["chars"] for r in rows) if rows else [0]
    print(f"切成 {len(rows)} 条 · 长度 p10 {lens[len(lens)//10]} / p50 {lens[len(lens)//2]} / p90 {lens[int(len(lens)*.9)]}")
    print(f"→ {OUT}")

    #: 并入主表
    main_f = pathlib.Path(r"D:\_work\id_regs\id_regs_v3.jsonl")
    merged = pathlib.Path(r"D:\_work\id_regs\id_regs_v4.jsonl")
    n = 0
    with open(merged, "w", encoding="utf-8") as fh:
        for p in (main_f, OUT):
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    fh.write(line)
                    n += 1
    print(f"合并 → {n:,} 条 → {merged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
