"""K12 教材 PDF 抽文本：有文本层的直接抽，扫描版列进 OCR 队列。

背景
----
`k12-task/pdf` 下有 173 本人教版/统编版教材（小学/初中/高中 × 数学、语文、英语、物理、
化学、生物、历史、地理、道德与法治、信息技术、美术）。这批是数字原生 PDF，抽文本比
扫描书便宜得多，正好补 corpus-v20 里「书籍只占 0.2%」和「中文教材/讲义缺失」的短板。

判据（逐页）
------------
对每页取 `page.get_text("text")`：
  - 去空白后字符数 >= MIN_CHARS_PER_PAGE（默认 80）记为「有文本层」；
  - 全书有文本页占比 >= DIGITAL_RATIO（默认 0.60）→ 判为 digital，正常抽；
  - 0.20 ~ 0.60 → partial（抽得到一部分，仍需 OCR 补）；
  - < 0.20 → scanned（整本扫描版，进 OCR 队列）。
注意教材里有大量图版页（美术、生物插图、数学几何图）天然没文字，所以阈值不能定太严，
否则会把正常教材误判成扫描版。

产物
----
  <out>/md/<slug>.md            抽到的正文（带书名/学科/学段头）
  <out>/report.json             逐本统计 + 汇总
  <out>/ocr_queue.csv           scanned/partial 的书单（给 OCR 队列用）
  <out>/index.jsonl             一行一本：slug/学段/学科/版本/pages/chars/text_pages/verdict

用法
----
    python ops/corpus/_k12_extract.py --root /root/autodl-tmp/from-051/k12-task/pdf \
        --out /root/autodl-tmp/k12_out

不删任何源文件；OCR 队列只是清单。
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys
import time

MIN_CHARS_PER_PAGE = 80
DIGITAL_RATIO = 0.60
PARTIAL_RATIO = 0.20
# 中文按 corpus 实测口径折算：zhwiki 210,334,868 字 → 165,932,472 token（0.789 token/字）
TOK_PER_CHAR_ZH = 0.789


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _open_pdf(p: pathlib.Path):
    """pymupdf 2.x 里 fitz 是弃用别名，新名字是 pymupdf；两个都试。"""
    try:
        import pymupdf as _m
    except ImportError:
        import fitz as _m
    return _m.open(p)


def slugify(p: pathlib.Path, root: pathlib.Path) -> str:
    rel = p.relative_to(root).with_suffix("")
    parts = [x for x in rel.parts if x != "pdf"]
    s = "__".join(parts)
    s = re.sub(r"[\\/:*?\"<>|\s]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:150]


def book_meta(p: pathlib.Path, root: pathlib.Path) -> dict:
    rel = p.relative_to(root)
    parts = rel.parts
    # 形如 pdf/初中/化学/人教版-人民教育出版社/xx.pdf 或 pdf/小学/数学/人教版/xx.pdf
    stage = parts[1] if len(parts) > 1 else ""
    subject = parts[2] if len(parts) > 2 else ""
    edition = parts[3] if len(parts) > 3 else ""
    return {
        "file": str(p),
        "stage": stage,
        "subject": subject,
        "edition": edition,
        "title": p.stem,
    }


def extract_one(p: pathlib.Path, root: pathlib.Path, min_chars: int = MIN_CHARS_PER_PAGE) -> dict:
    meta = book_meta(p, root)
    pages_text: list[str] = []
    pages_with_text = 0
    total_chars = 0
    try:
        doc = _open_pdf(p)
    except Exception as e:  # 坏文件也要记账，不能静默跳过
        meta.update({"error": f"{type(e).__name__}: {e}", "pages": 0, "chars": 0,
                     "text_pages": 0, "verdict": "error"})
        return {"meta": meta, "text": ""}

    n_pages = doc.page_count
    for page in doc:
        try:
            t = page.get_text("text") or ""
        except Exception:
            t = ""
        t = t.replace("\x00", " ")
        stripped = re.sub(r"\s+", "", t)
        if len(stripped) >= min_chars:
            pages_with_text += 1
        if stripped:
            total_chars += len(stripped)
            pages_text.append(t)
    doc.close()

    ratio = pages_with_text / max(n_pages, 1)
    if ratio >= DIGITAL_RATIO:
        verdict = "digital"
    elif ratio >= PARTIAL_RATIO:
        verdict = "partial"
    else:
        verdict = "scanned"

    meta.update({
        "pages": n_pages,
        "text_pages": pages_with_text,
        "text_ratio": round(ratio, 4),
        "chars": total_chars,
        "tok_est": int(total_chars * TOK_PER_CHAR_ZH),
        "verdict": verdict,
        "slug": slugify(p, root),
    })
    return {"meta": meta, "text": "\n\n".join(pages_text)}


def main() -> int:
    ap = argparse.ArgumentParser(description="K12 教材 PDF 抽文本 + 判扫描版")
    ap.add_argument("--root", required=True, help="pdf 根目录")
    ap.add_argument("--out", required=True, help="产物目录")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 本（试跑用）")
    ap.add_argument("--min-chars", type=int, default=MIN_CHARS_PER_PAGE)
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    out = pathlib.Path(args.out)
    (out / "md").mkdir(parents=True, exist_ok=True)

    pdfs = sorted(root.rglob("*.pdf"))
    if args.limit:
        pdfs = pdfs[: args.limit]
    say(f"{len(pdfs)} 本 PDF · 输出 {out}")

    rows = []
    t0 = time.time()
    for i, p in enumerate(pdfs, 1):
        r = extract_one(p, root, args.min_chars)
        meta, text = r["meta"], r["text"]
        rows.append(meta)
        if meta["verdict"] != "error" and text.strip():
            head = (f"# {meta['title']}\n\n"
                    f"学段：{meta['stage']} ｜ 学科：{meta['subject']} ｜ 版本：{meta['edition']}\n\n")
            (out / "md" / f"{meta['slug']}.md").write_text(head + text, encoding="utf-8")
        if i % 10 == 0 or i == len(pdfs):
            el = time.time() - t0
            say(f"  {i}/{len(pdfs)} · {el:.0f}s · 最近 {meta['verdict']} "
                f"{meta['chars']:,} 字 · {meta['title'][:30]}")

    total_chars = sum(r["chars"] for r in rows)
    by_verdict: dict[str, int] = {}
    for r in rows:
        by_verdict[r["verdict"]] = by_verdict.get(r["verdict"], 0) + 1
    tok_est = int(total_chars * TOK_PER_CHAR_ZH)

    report = {
        "root": str(root),
        "books": len(rows),
        "chars": total_chars,
        "tok_est": tok_est,
        "by_verdict": by_verdict,
        "by_stage": {},
        "by_subject": {},
        "seconds": round(time.time() - t0, 1),
        "note": "不删源文件；ocr_queue.csv 只是清单",
    }
    for r in rows:
        for key, bucket in (("stage", "by_stage"), ("subject", "by_subject")):
            d = report[bucket].setdefault(r[key] or "?", {"books": 0, "chars": 0})
            d["books"] += 1
            d["chars"] += r["chars"]

    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    with open(out / "index.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "ocr_queue.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "stage", "subject", "title", "pages", "text_ratio", "verdict"])
        for r in rows:
            if r["verdict"] in ("scanned", "partial", "error"):
                w.writerow([r["file"], r["stage"], r["subject"], r["title"],
                            r["pages"], r.get("text_ratio", 0), r["verdict"]])

    say("== 完成 ==")
    say(f"  书 {report['books']} · 字数 {total_chars:,} · 估 token {tok_est:,}")
    say(f"  判定 {by_verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
