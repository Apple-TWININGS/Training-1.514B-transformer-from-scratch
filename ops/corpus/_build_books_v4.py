"""OCR 教材 → 训练用 books_zh（v4：页级去重 + 跨书去重 + 页眉剥离 + 公式碎片闸）。

和 worker 那版 `page_dedupe.py` 的区别：
  1. **跨书**也去重。同一本教材的不同版本（`…原书第5版` 与 `…-checkpoint`）页级签名完全一致，
     旧版只在"同书内"比，漏掉了整本重复；
  2. 公式碎片页在切 token **之前**丢（`_quality_gate.page_is_formula_fragment`）；
  3. 产出的计数全部落 `_books_v4.json`，文档里每个数字都能回到这里。

    python _build_books_v4.py --src /root/autodl-tmp/ocr_merged \
        --tok /root/autodl-tmp/tokenizer65k/tokenizer.json \
        --out /root/autodl-tmp/corpus-clean-v3/books_zh \
        --report /root/repo/docs/_books_v4.md
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, "/root/repo")
from ops.corpus.page_dedupe import jaccard, minhash, strip_headers  # noqa: E402
from ops.corpus._quality_gate import page_is_formula_fragment      # noqa: E402

EOS = 1
J_TH = 0.90
MIN_CHARS = 40


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--max-chars", type=int, default=0, help="0=不限；只取前 N 字（调试用）")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tok)
    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sheets = sorted(src.glob("*.txt"))
    global_pages: dict[tuple[int, ...], str] = {}    #: 页签名 → 首次出现的书名（跨书去重）
    rows = []
    tot = dict(books=len(sheets), pages_in=0, pages_dup_book=0, pages_dup_cross=0,
               pages_formula=0, pages_short=0, pages_out=0, chars_in=0, chars_out=0,
               hdr_lines=0, tokens=0)

    fh = open(out / "books_zh.bin", "wb")
    for f in sheets:
        text = f.read_text(encoding="utf-8", errors="replace")
        pages = [p for p in text.split("\n\n") if p.strip()]
        tot["pages_in"] += len(pages)
        tot["chars_in"] += sum(len("".join(p.split())) for p in pages)
        pages, removed = strip_headers(pages)
        tot["hdr_lines"] += removed

        seen: dict[tuple[int, ...], int] = {}
        keep = []
        for p in pages:
            p = p.strip()
            n = len("".join(p.split()))
            if n < MIN_CHARS:
                tot["pages_short"] += 1
                continue
            if page_is_formula_fragment(p):
                tot["pages_formula"] += 1
                continue
            sig = minhash(p)
            if any(jaccard(sig, s2) >= J_TH for s2 in seen):
                tot["pages_dup_book"] += 1
                continue
            if sig in global_pages:
                tot["pages_dup_cross"] += 1
                continue
            seen[sig] = len(keep)
            global_pages[sig] = f.stem
            keep.append(p)

        nb = nt = 0
        for p in keep:
            ids = tk.encode(p).ids
            if not ids:
                continue
            fh.write(np.asarray(ids, dtype="<u2").tobytes())
            fh.write(np.array([EOS], dtype="<u2").tobytes())
            nt += len(ids)
            nb += 1
        tot["pages_out"] += len(keep)
        tot["tokens"] += nt
        tot["chars_out"] += sum(len("".join(p.split())) for p in keep)
        rows.append({"book": f.stem, "pages_in": len(pages), "pages_out": len(keep),
                     "hdr_lines": removed, "tokens": nt})
    fh.close()

    (out / "state.json").write_text(json.dumps({"files": 1, "docs": rows.__len__(),
                                               "tokens": tot["tokens"]}, ensure_ascii=False),
                                    encoding="utf-8")
    summary = {k: v for k, v in tot.items()}
    summary["drop"] = {
        "dup_in_book": tot["pages_dup_book"], "dup_cross_book": tot["pages_dup_cross"],
        "formula": tot["pages_formula"], "short": tot["pages_short"]}
    pathlib.Path(a.report).with_suffix(".json").write_text(
        json.dumps({"summary": summary, "books": rows}, ensure_ascii=False), encoding="utf-8")

    md = ["# OCR 教材清洗（v4）", "",
          f"- 书 {tot['books']:,} · 页 {tot['pages_in']:,} → 保留 **{tot['pages_out']:,}**"
          f"（{(tot['pages_out']/max(tot['pages_in'],1)):.1%}）",
          f"- 丢页：同书重复 {tot['pages_dup_book']:,} · **跨书重复 {tot['pages_dup_cross']:,}**"
          f" · 公式碎片 {tot['pages_formula']:,} · 过短 {tot['pages_short']:,}",
          f"- 页眉行剥离 {tot['hdr_lines']:,}",
          f"- 字 {tot['chars_in']:,} → {tot['chars_out']:,}",
          f"- **token {tot['tokens']:,}**", "",
          "| 书 | 页 | 保留 | 页眉行 | token |", "|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: -x["tokens"])[:25]:
        md.append(f"| {r['book'][:38]} | {r['pages_in']} | {r['pages_out']} | "
                  f"{r['hdr_lines']} | {r['tokens']:,} |")
    pathlib.Path(a.report).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:7]))
    print("→", a.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
