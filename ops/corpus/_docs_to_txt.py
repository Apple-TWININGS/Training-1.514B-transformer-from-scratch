# -*- coding: utf-8 -*-
"""本地文档 → 清洗后的 txt（喂给 ops/sft/_build_internal_qa2.py）

处理 PDF / DOCX / PPTX，剥页眉页脚与表头块，写出到目标目录。
扫描件（无文字层）单独报告，不产出空文件。

用法：
  python _docs_to_txt.py --src "D:\\_work\\sft_test" --dst "E:\\_oss_rules_txt"
  python _docs_to_txt.py --src "D:\\周报及培训\\培训" --dst "E:\\_oss_rules_txt"
"""
import argparse
import pathlib
import re
import sys

JUNK = [re.compile(p) for p in (
    r"^第\s*\d+\s*页\s*共\s*\d+\s*页$",
    r"^PT\.?\s*OBSIDIAN\s*STAINLESS(\s*STEEL)?$",
    r"^文件编号[:：]?$", r"^版\s*次[:：]?$", r"^文件名称[:：]?$",
    r"^发布日期[:：]?$", r"^文件分类[:：]?$", r"^页\s*数[:：]?$",
    r"^管理规定体系$", r"^Q/OSS[-A-Z0-9-]+$", r"^[A-Z]/\d+$",
    r"^\s*\d{4}\s*年\s*\d{1,2}\s*月\s*$", r"^共\s*\d+\s*页$",
    r"^©", r"^保密$", r"^内部资料$",
)]


def read_pdf(p):
    import fitz
    d = fitz.open(p)
    t = "\n".join(pg.get_text("text") for pg in d)
    n = len(d)
    d.close()
    return t, n


def read_docx(p):
    import docx
    d = docx.Document(str(p))
    out = [x.text for x in d.paragraphs]
    for tb in d.tables:
        for row in tb.rows:
            out.append("\t".join(c.text for c in row.cells))
    return "\n".join(out), 0


def read_pptx(p):
    import pptx
    pr = pptx.Presentation(str(p))
    out = []
    for i, s in enumerate(pr.slides):
        for sh in s.shapes:
            if sh.has_text_frame and sh.text_frame.text.strip():
                out.append(sh.text_frame.text)
            if getattr(sh, "has_table", False) and sh.has_table:
                for row in sh.table.rows:
                    out.append("\t".join(c.text for c in row.cells))
    return "\n".join(out), len(pr.slides)


def clean(t):
    t = t.replace("\u3000", " ").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    lines = [ln.strip() for ln in t.split("\n")]
    lines = [ln for ln in lines if ln and not any(j.match(ln) for j in JUNK)]
    out, buf = [], ""
    for ln in lines:
        if len(ln) <= 1:
            continue
        if buf and not re.search(r"[。；：！？\)）】”]$", buf) and len(buf) > 8:
            buf += ln
        else:
            if buf:
                out.append(buf)
            buf = ln
        if len(buf) > 400:
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--min-chars", type=int, default=400)
    a = ap.parse_args()
    src, dst = pathlib.Path(a.src), pathlib.Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    files = [p for p in src.rglob("*")
             if p.suffix.lower() in (".pdf", ".docx", ".pptx")]
    print("源 %s · 候选 %d · 目标 %s" % (src, len(files), dst), flush=True)

    ok = scanned = err = 0
    total = 0
    for p in files:
        suf = p.suffix.lower()
        try:
            if suf == ".pdf":
                t, n = read_pdf(p)
            elif suf == ".docx":
                t, n = read_docx(p)
            else:
                t, n = read_pptx(p)
        except Exception as e:  # noqa: BLE001
            print("  !! %-50s %s" % (p.name[:50], type(e).__name__))
            err += 1
            continue
        t = clean(t)
        if len(t) < a.min_chars:
            print("  ~~ %-50s 文字层太少（%d 字，%d 页）" % (p.name[:50], len(t), n))
            scanned += 1
            continue
        out = dst / (p.stem.replace("/", "_") + ".txt")
        out.write_text(t, encoding="utf-8")
        ok += 1
        total += len(t)
        print("  OK %-50s %6d 字" % (p.name[:50], len(t)), flush=True)

    print("\n=== 汇总 ===")
    print("  转出 %d 份 · %d 字（约 %d 万）" % (ok, total, total // 10000))
    print("  扫描件/文字层不足 %d 份" % scanned)
    print("  失败 %d 份" % err)
    print("  输出目录 %s" % dst)


if __name__ == "__main__":
    sys.exit(main())
