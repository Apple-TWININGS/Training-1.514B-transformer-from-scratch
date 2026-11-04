# -*- coding: utf-8 -*-
r"""OpenStax 开放教材取数：下 PDF → 抽文本层 → 65k 分词 → 分片 bin。

为什么用它补「化学 0 / 物理 0.023B」这两个洞
--------------------------------------------
中文维基的化学/物理天花板只有 0.033B（关键词密度筛到底了），中文教材只能靠扫描 OCR，
而 OpenStax 是**数字原生 PDF**（有文本层，不需要 OCR），授权是 CC BY / CC BY-NC-SA，
覆盖化学、物理、微积分、生物、天文这些我们最薄的基础学科，正好补「教材/专业」那一档。

**授权注意**：逐本记 `license_name`，`NC` 的那批只能在非商业用途使用（本项目是研究/论文，
可以用，但要在文档里标明；哪天要商用必须换掉）。

用法
----
    python ops/corpus/_openstax_pull.py --list            # 只列书单与授权
    python ops/corpus/_openstax_pull.py --books chemistry-2e,university-physics-volume-1
    python ops/corpus/_openstax_pull.py --group stem      # 预置的 STEM 书单
    python ops/corpus/_openstax_pull.py --group stem --tok <tokenizer.json> --bins D:\_os_bins

产物
----
    <out>/pdf/<slug>.pdf          原始 PDF（保留，可复现）
    <out>/md/<slug>.md            抽出来的文本（带书名/授权头）
    <out>/os_text_state.json      逐本状态：页数、字符数、license、token 数
    <bins>/openstax-000.bin ...   65k uint16 分片（给 v21 用）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

API = "https://openstax.org/apps/cms/api/v2/pages/?type=books.Book&fields=*&limit=500"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# 预置：基础学科（我们的薄处）优先，应用/医学/经管放第二批
GROUPS = {
    "stem": [
        "chemistry-2e", "chemistry-atoms-first-2e", "organic-chemistry",
        "university-physics-volume-1", "university-physics-volume-2", "university-physics-volume-3",
        "college-physics-2e", "calculus-volume-1", "calculus-volume-2", "calculus-volume-3",
        "algebra-and-trigonometry-2e", "precalculus-2e", "college-algebra-2e",
        "introductory-statistics-2e", "biology-2e", "concepts-of-biology",
        "microbiology", "anatomy-and-physiology-2e", "astronomy-2e",
        "principles-of-economics-3e", "principles-of-accounting-volume-1",
    ],
    "chem_phys": [
        "chemistry-2e", "chemistry-atoms-first-2e", "organic-chemistry",
        "university-physics-volume-1", "university-physics-volume-2", "university-physics-volume-3",
        "college-physics-2e",
    ],
}


def _get(url: str, timeout: int = 60) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def fetch_booklist() -> dict[str, dict]:
    d = json.loads(_get(API, 90))
    out = {}
    for it in d.get("items", []):
        # Wagtail 的 fields=* 把 slug 放在 meta 里，不在顶层（顶层只有 id/meta/title）
        slug = it.get("slug") or (it.get("meta") or {}).get("slug")
        if not slug:
            continue
        out[slug] = {
            "slug": slug,
            "title": it.get("title"),
            "license_name": it.get("license_name"),
            "license_url": it.get("license_url"),
            "pdf_url": it.get("pdf_url") or it.get("high_resolution_pdf_url"),
        }
    return out


def download(slug: str, url: str, dest: Path) -> bool:
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"  已有 {dest.name} ({dest.stat().st_size/1e6:.0f} MB)，跳过下载")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            got += len(chunk)
            if got % (20 << 20) < (1 << 20):
                el = max(0.1, time.time() - t0)
                print(f"    {got/1e6:.0f}/{total/1e6:.0f} MB  {got/1e6/el:.1f} MB/s", flush=True)
    print(f"  下载 {dest.name}: {dest.stat().st_size/1e6:.0f} MB / {time.time()-t0:.0f}s")
    return True


def extract_text(pdf: Path, md: Path, meta: dict) -> dict:
    import pymupdf  # 1.24+ 用 pymupdf，旧版是 fitz
    doc = pymupdf.open(pdf)
    pages, chars = 0, 0
    parts = []
    for i, page in enumerate(doc):
        t = page.get_text("text")
        if not t.strip():
            continue
        pages += 1
        chars += len(t)
        parts.append(f"\n\n<!-- page {i+1} -->\n{t}")
    doc.close()
    head = (
        f"# {meta.get('title')}\n\n"
        f"来源：OpenStax（https://openstax.org/books/{meta['slug']}）\n"
        f"授权：{meta.get('license_name')} {meta.get('license_url')}\n"
    )
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text(head + "".join(parts), encoding="utf-8")
    return {"pages": pages, "chars": chars}


def tokenize(md_path: Path, tok, eos: int) -> list[int]:
    text = md_path.read_text(encoding="utf-8", errors="replace")
    ids = tok.encode(text).ids
    return ids + [eos]


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenStax 开放教材取数（PDF 文本层，非 OCR）")
    ap.add_argument("--out", default=r"D:\_openstax")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--group", default="", choices=["", *GROUPS.keys()])
    ap.add_argument("--books", default="", help="逗号分隔 slug；空=配合 --group")
    ap.add_argument("--tok", default="")
    ap.add_argument("--bins", default="")
    ap.add_argument("--eos", type=int, default=1)
    ap.add_argument("--chunk-tokens", type=int, default=100_000_000)
    args = ap.parse_args()

    books = fetch_booklist()
    print(f"OpenStax 书目 {len(books)} 本")
    if args.list:
        for slug, m in sorted(books.items(), key=lambda kv: kv[1]["title"] or ""):
            print(f"  {slug:38s} {m['license_name']}")
        return 0

    want = [s for s in args.books.split(",") if s]
    if not want and args.group:
        want = GROUPS[args.group]
    if not want:
        print("要么 --books，要么 --group（stem / chem_phys）", file=sys.stderr)
        return 2
    missing = [s for s in want if s not in books]
    if missing:
        print(f"警告：这些 slug 不在书目里，跳过 {missing}", file=sys.stderr)
    want = [s for s in want if s in books]

    out = Path(args.out)
    (out / "pdf").mkdir(parents=True, exist_ok=True)
    state_p = out / "os_text_state.json"
    state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {}

    tok = None
    if args.tok:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tok)
        print("分词器已载入")

    for slug in want:
        m = books[slug]
        print(f"[{slug}] {m['title']} · {m['license_name']}")
        if not m.get("pdf_url"):
            print("  没有 pdf_url，跳过")
            continue
        pdf = out / "pdf" / f"{slug}.pdf"
        md = out / "md" / f"{slug}.md"
        try:
            download(slug, m["pdf_url"], pdf)
            st = extract_text(pdf, md, m)
            st.update({"title": m["title"], "license_name": m["license_name"],
                       "license_url": m["license_url"], "pdf_mb": round(pdf.stat().st_size / 1e6, 1)})
            if tok is not None:
                ids = tokenize(md, tok, args.eos)
                st["tokens"] = len(ids)
                state.setdefault("_bin_ids", {})
                state["_bin_ids"][slug] = ids
            state[slug] = st
            print(f"  页 {st['pages']} / 字符 {st['chars']:,}"
                  + (f" / token {st.get('tokens', 0):,}" if tok else ""))
        except Exception as e:  # 单本失败不影响整批
            state[slug] = {"error": f"{type(e).__name__}: {e}"}
            print(f"  失败：{type(e).__name__}: {e}")
        state_p.write_text(json.dumps({k: v for k, v in state.items() if k != "_bin_ids"},
                                      ensure_ascii=False, indent=2), encoding="utf-8")

    if tok is not None and args.bins:
        import numpy as np
        bins = Path(args.bins)
        bins.mkdir(parents=True, exist_ok=True)
        flat: list[int] = []
        for slug in want:
            flat.extend(state.get("_bin_ids", {}).get(slug, []))
        total = len(flat)
        n = 0
        pos = 0
        while pos < total:
            part = np.asarray(flat[pos:pos + args.chunk_tokens], dtype="<u2")
            p = bins / f"openstax-{n:03d}.bin"
            part.tofile(p)
            print(f"  分片 {p.name} {part.size:,} token")
            pos += part.size
            n += 1
        (bins / "openstax_state.json").write_text(
            json.dumps({"tokens": total, "shards": n, "books": len(want)}, ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"总 token {total:,} → {bins}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
