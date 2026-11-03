"""把 D:\\周报及培训\\培训 里所有 PDF/DOCX/PPTX 抽成文本，供蒸馏当知识源。

为什么先抽：这些是公司自己的培训材料（廉洁反商业贿赂、全面风控、制度治企、
信息安全、人力资源…），比任何公开数据都贴近「中国员工在印尼现场会问什么」。
蒸馏时把它们当上下文喂给 API，答案才具体到制度名和流程。

    py extract_training.py --src "D:\\周报及培训\\培训" --out D:\\_work\\oss_train
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import pymupdf


def pdf_text(p: pathlib.Path) -> str:
    d = pymupdf.open(str(p))
    pages = []
    for i in range(d.page_count):
        t = d[i].get_text()
        if t.strip():
            pages.append(t)
    d.close()
    return "\n\n".join(pages)


def docx_text(p: pathlib.Path) -> str:
    import zipfile
    with zipfile.ZipFile(p) as z:
        xml = z.read("word/document.xml").decode("utf-8", "ignore")
    xml = re.sub(r"</w:p>", "\n", xml)
    return re.sub(r"<[^>]+>", "", xml)


def pptx_text(p: pathlib.Path) -> str:
    import zipfile
    out = []
    with zipfile.ZipFile(p) as z:
        names = sorted(n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n))
        for n in names:
            xml = z.read(n).decode("utf-8", "ignore")
            xml = re.sub(r"</a:p>", "\n", xml)
            out.append(re.sub(r"<[^>]+>", "", xml))
    return "\n\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        try:
            if ext == ".pdf":
                t = pdf_text(p)
            elif ext == ".docx":
                t = docx_text(p)
            elif ext == ".pptx":
                t = pptx_text(p)
            else:
                continue
        except Exception as exc:
            print(f"  失败 {p.name}: {type(exc).__name__}")
            continue
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
        chars = len("".join(t.split()))
        if chars < 200:
            print(f"  跳过（太短 {chars} 字）{p.name}")
            continue
        dst = out / (p.stem[:80] + ".txt")
        dst.write_text(t, encoding="utf-8")
        rows.append({"file": p.name, "chars": chars, "out": dst.name,
                     "dir": str(p.parent.name)})
        print(f"  {chars:8,d} 字  {p.name[:52]}")

    (out / "_index.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    tot = sum(r["chars"] for r in rows)
    print(f"\n抽出 {len(rows)} 个文件 · 合计 {tot:,} 字")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
