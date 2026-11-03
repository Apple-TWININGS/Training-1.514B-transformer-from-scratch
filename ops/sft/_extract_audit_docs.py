"""把五本审计合规档案里的**文字层文档**抽成纯文本（零成本，扫描件跳过）。

抽什么
------
· `.txt` / `.md`        → 直接读（审计底稿常是纯文本，最肥）
· `.docx` / `.pptx`     → 解 zip 里的 xml 去标签
· `.pdf`                → 只抽前 3 页就有 ≥100 字的（文字层）；扫描件跳过，留给 OCR

输出
----
`D:\\_work\\audit_text\\<目录名>\\<原文件名>.txt` + `_index.json`

    py _extract_audit_docs.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import zipfile

ROOTS = ["内部审计", "内部控制", "环保案件", "合规管理", "履职评价"]
BASE = pathlib.Path(r"D:\My Works")
MIN_PROBE_CHARS = 100      #: 前 3 页少于这个数就当扫描件


def docx_text(p: pathlib.Path) -> str:
    with zipfile.ZipFile(p) as z:
        names = [n for n in z.namelist() if n == "word/document.xml"]
        if not names:
            return ""
        xml = z.read(names[0]).decode("utf-8", "ignore")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<[^>]+>", "", xml)
    return re.sub(r"\n{3,}", "\n\n", xml).strip()


def pptx_text(p: pathlib.Path) -> str:
    out = []
    with zipfile.ZipFile(p) as z:
        slides = sorted(n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n))
        for n in slides:
            xml = z.read(n).decode("utf-8", "ignore")
            xml = re.sub(r"</a:p>", "\n", xml)
            out.append(re.sub(r"<[^>]+>", "", xml))
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(out)).strip()


def pdf_text(p: pathlib.Path):
    """返回 (文本, 是否扫描件)。"""
    import pymupdf
    try:
        d = pymupdf.open(str(p))
    except Exception:
        return "", True
    n = d.page_count
    if n == 0:
        d.close()
        return "", True
    probe = sum(len(d[i].get_text().strip()) for i in range(min(3, n)))
    if probe < MIN_PROBE_CHARS:
        d.close()
        return "", True            #: 扫描件
    parts = []
    for i in range(n):
        t = d[i].get_text()
        if t.strip():
            parts.append(t)
    d.close()
    return "\n\n".join(parts), False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\_work\audit_text")
    ap.add_argument("--max-mb", type=float, default=200.0, help="单文件超过这个大小跳过")
    ap.add_argument("--base", default="", help="根目录；给了就用它 + --names，否则用内置的 D:\\My Works 五本")
    ap.add_argument("--names", nargs="*", default=[], help="--base 下的子目录名")
    a = ap.parse_args()

    if a.base:
        global BASE, ROOTS
        BASE = pathlib.Path(a.base)
        ROOTS = list(a.names)

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    stat = {"txt": 0, "docx": 0, "pptx": 0, "pdf_text": 0, "pdf_scan": 0, "skip_big": 0, "fail": 0}
    chars_total = 0

    for root_name in ROOTS:
        d = BASE / root_name
        if not d.is_dir():
            continue
        dst_dir = out / root_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        n_doc = 0
        for p in d.rglob("*"):
            try:
                if not p.is_file():
                    continue
            except OSError:
                continue
            ext = p.suffix.lower()
            if ext not in (".txt", ".md", ".docx", ".pptx", ".pdf"):
                continue
            try:
                if p.stat().st_size > a.max_mb * (1 << 20):
                    stat["skip_big"] += 1
                    continue
            except OSError:
                continue
            try:
                if ext in (".txt", ".md"):
                    text = p.read_text(encoding="utf-8", errors="replace")
                    stat["txt"] += 1
                elif ext == ".docx":
                    text = docx_text(p)
                    stat["docx"] += 1
                elif ext == ".pptx":
                    text = pptx_text(p)
                    stat["pptx"] += 1
                else:
                    text, scanned = pdf_text(p)
                    if scanned:
                        stat["pdf_scan"] += 1
                        continue
                    stat["pdf_text"] += 1
            except Exception:
                stat["fail"] += 1
                continue
            text = re.sub(r"[ \t]+", " ", text).strip()
            if len(text) < 200:
                continue
            dst = dst_dir / (p.stem[:100] + ".txt")
            k = 1
            while dst.exists():
                dst = dst_dir / f"{p.stem[:96]}_{k}.txt"
                k += 1
            dst.write_text(text, encoding="utf-8")
            chars_total += len("".join(text.split()))
            index.append({"dir": root_name, "src": str(p.relative_to(d)), "out": str(dst),
                          "chars": len("".join(text.split()))})
            n_doc += 1
            if n_doc % 200 == 0:
                print(f"  {root_name}: {n_doc} 篇 · 累计 {chars_total/1e6:.1f}M 字", flush=True)
        print(f"[{root_name}] 抽出 {n_doc} 篇", flush=True)

    (out / "_index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(f"\n===== 汇总 =====")
    print(f"  抽成 {len(index):,} 篇 · {chars_total:,} 字（约 {chars_total/1.3/1e6:.1f}M token）")
    print(f"  统计: {stat}")
    printed = pathlib.Path(out / "_index.json")
    print(f"→ {out}  ({printed.stat().st_size/1e6:.1f} MB 索引)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
