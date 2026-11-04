"""把**有文字层**的 PDF 直接抽成干净文本（本地跑，不用 GPU、不用上传 PDF）。

为什么值得单独做一遍：47 本扫描书要 OCR，得先把 6 GB PDF 传到 002，
而实测上行只有 **82 KB/s**（21 小时）。而这 60 本本来就有文字层，
在本机抽完只剩几十 MB 文本，12 分钟就能传上去。

    py extract_textlayer.py --list D:\\_work\\pdf_list.txt --only TEXT \
        --out D:\\_work\\textlayer_out --report D:\\_work\\textlayer_report.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics

import pymupdf

CJK = re.compile(r"[\u4e00-\u9fff]")
#: 页眉页脚常见形态：页码、"第 X 页"、纯数字、书名重复行
PAGENO = re.compile(r"^[\s\-–—]*(\d{1,4}|第\s*\d+\s*页|Page\s*\d+)[\s\-–—]*$", re.I)


def clean_page(text: str) -> str:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if PAGENO.match(s):
            continue
        if len(s) <= 3 and not CJK.search(s):
            continue
        out.append(s)
    return "\n".join(out)


def dedupe_pages(pages: list[str], th: float = 0.92) -> list[str]:
    """同一本书里整页重复的（扫描重排、双栏拆错）只留一份。"""
    from difflib import SequenceMatcher
    keep: list[str] = []
    for p in pages:
        norm = "".join(p.split())
        dup = False
        for k in keep[-40:]:
            if abs(len(k) - len(norm)) > 0.25 * max(len(k), 1):
                continue
            if SequenceMatcher(None, k, norm).quick_ratio() < th:
                continue
            if SequenceMatcher(None, k, norm).ratio() >= th:
                dup = True
                break
        if not dup:
            keep.append(norm)
    #: 返回原文（不是归一化文本）
    res, seen = [], set()
    for p, k in zip(pages, keep):
        if k in seen:
            continue
        seen.add(k)
        res.append(p)
    return res


def strip_headers(pages: list[str]) -> tuple[list[str], int]:
    """某行在 ≥30% 页面的首/末行出现 → 视为页眉页脚，删掉。"""
    from collections import Counter
    cnt = Counter()
    for p in pages:
        ls = [x for x in p.splitlines() if x.strip()]
        if not ls:
            continue
        for cand in {ls[0], ls[-1]}:
            if len(cand) < 60:
                cnt[cand] += 1
    thr = max(3, int(len(pages) * 0.3))
    hdr = {k for k, v in cnt.items() if v >= thr}
    removed = 0
    out = []
    for p in pages:
        ls = [x for x in p.splitlines() if x.strip()]
        if not ls:
            continue
        if ls[0] in hdr:
            removed += 1
            ls = ls[1:]
        if ls and ls[-1] in hdr:
            removed += 1
            ls = ls[:-1]
        out.append("\n".join(ls))
    return out, removed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--min-chars", type=int, default=80)
    a = ap.parse_args()

    paths = [l.strip() for l in pathlib.Path(a.list).read_text(encoding="utf-8").splitlines() if l.strip()]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in paths:
        f = pathlib.Path(p)
        try:
            d = pymupdf.open(p)
        except Exception as exc:
            rows.append({"file": f.name, "err": f"{type(exc).__name__}"})
            continue
        n = d.page_count
        if n == 0:
            rows.append({"file": f.name, "err": "BROKEN"}); d.close(); continue
        idx = sorted(set([0, n // 4, n // 2, 3 * n // 4, n - 1]))
        avg = statistics.mean(len(d[i].get_text().strip()) for i in idx)
        if avg < 200:                       #: 文字层不可用，留给 OCR
            rows.append({"file": f.name, "skip": "SCAN", "avg": round(avg)}); d.close(); continue

        pages, hdr = [], 0
        for i in range(n):
            t = clean_page(d[i].get_text())
            if len("".join(t.split())) >= a.min_chars:
                pages.append(t)
        d.close()
        pages, hdr = strip_headers(pages)
        before = len(pages)
        pages = dedupe_pages(pages)
        text = "\n\n".join(pages)
        chars = len("".join(text.split()))
        dst = out / (f.stem[:120] + ".txt")
        dst.write_text(text, encoding="utf-8")
        rows.append({"file": f.name, "pages": n, "kept": len(pages), "dup": before - len(pages),
                     "hdr": hdr, "chars": chars, "avg": round(avg), "out": dst.name})
        print(f"  {f.name[:44]:46s} {n:5d}页 → {len(pages):5d}页  重复{before-len(pages):4d}  "
              f"页眉{hdr:4d}  {chars:9,d}字")

    ok = [r for r in rows if "chars" in r]
    sk = [r for r in rows if r.get("skip") == "SCAN"]
    bad = [r for r in rows if r.get("err")]
    tot = sum(r["chars"] for r in ok)
    print(f"\n抽取完成 {len(ok)} 本 · 跳过(需OCR) {len(sk)} 本 · 坏 {len(bad)} 本")
    print(f"合计 {tot:,} 字（约 {tot/1.3/1e6:.1f}M token）")
    pathlib.Path(a.report).write_text(
        json.dumps({"summary": {"ok": len(ok), "skip": len(sk), "bad": len(bad), "chars": tot},
                    "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", a.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
