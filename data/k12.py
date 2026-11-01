"""``data/k12.py`` —— 把 K-12 教材 PDF 抽成**多学科混排**语料域。

为什么需要第三个域
------------------
论文现有两个域：wiki（中文散文）与代码（ASCII 为主）。两者分开证明了 ``subchar`` 的
「细」是**汉字专属**的（wiki 2.42 token/字 → 代码 1.05）。缺的是第三种混排：

    中文散文 + 英文单词 + 数学公式/希腊字母 + 阿拉伯数字，塞在同一篇文档里。

教材正好是这种文本的天然产地（尤其物理/化学/数学），而它是 wiki 与代码都不覆盖的。
所以本模块建 ``corpus/k12-mix``：**独立的新域，不碰任何既有语料**。

两步走，与 ``data/mnbvc.py`` 同构
--------------------------------
1. ``extract``：PDF → 逐页文本（**一页 = 一篇文档**）。需要 PyMuPDF。
   实测这批判 PDF **带真文本层**（语文五年级上册 133 页抽出 300~1500 字/页），
   所以不需要 OCR，也没有 OCR 噪声。
2. ``build``：逐页 JSONL → 归一化 → 去重 → 落 ``corpus/k12-mix``。

⚠️ 为什么 build 里把 ``stage_sample`` 的 ``min_chars`` / ``dedup`` 关掉：那两条过滤
必须在这里**先做**，否则拿不到「按学科」的文档数与字符数（stage_sample 不知道学科）。
过滤口径本身没变，用的还是 ``data.pipeline.normalize`` 与 ``doc_id``；因此
``sum(per_subject.chars) == manifest.stats.chars_kept`` 是恒等式，可当场核对。

用法::

    python -m data.k12 extract --pdf-root /root/autodl-tmp/k12-task/pdf \\
        --inventory download_list.json --out /root/autodl-tmp/k12-task
    python -m data.k12 build --src <上面那个 out> --out corpus/k12-mix \\
        --report research/results/k12-mix-corpus.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Iterator

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

#: 页码行：整行只有 1~4 位阿拉伯数字，或 2 位以上罗马数字。
#: ⚠️ 罗马数字要求 ≥2 位是故意的：单字母 ``I`` / ``V`` / ``C`` 在英语教材里是**正文**
#: （section 标记、字母表练习），当成页码删掉就是静默丢正文。
_PAGE_NO = re.compile(r"^\s*(?:\d{1,4}|[IVXLC]{2,6})\s*$")
#: 目录点线行：``……`` 或 ``. . . `` 占比过半。
_DOT_LEADER = re.compile(r"^[\s.·…]{6,}$")


def clean_page(text: str) -> str:
    """去掉页眉页脚级的噪声：纯页码行、目录点线行。

    只做这两类 —— 其余一律保留。教材页面上还有插图标签、习题编号等，它们看起来像
    噪声，但对「中英数符号混排」这个研究问题**正是信号**，不该被洗掉。
    """
    keep = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            keep.append("")
            continue
        if _PAGE_NO.match(s) or _DOT_LEADER.match(s):
            continue
        keep.append(s)
    return "\n".join(keep)


def extract_book(pdf: str, meta: dict) -> dict:
    """抽一本书的全部页。返回 ``{"pages": [...], "stats": {...}}``（供并行 worker 调用）。"""
    import pymupdf

    pages: list[dict] = []
    raw_chars = kept_chars = 0
    with pymupdf.open(pdf) as doc:
        n_pages = doc.page_count
        for i in range(n_pages):
            raw = doc[i].get_text()
            raw_chars += len(raw)
            text = clean_page(raw)
            if len(text.strip()) < 200:      # 与既有语料同口径的 min_chars
                continue
            kept_chars += len(text)
            pages.append({"subject": meta["corpus_subject"], "stage": meta["stage"],
                          "version": meta["version"], "book": meta["book"],
                          "page": i + 1, "text": text})
    return {"pages": pages, "stats": {**{k: meta[k] for k in
                                        ("path", "corpus_subject", "stage", "version", "book")},
                                      "pages": n_pages, "raw_chars": raw_chars,
                                      "kept_pages": len(pages), "kept_chars": kept_chars}}


def _one(job: tuple[str, dict]) -> dict:
    path, meta = job
    try:
        return extract_book(path, meta)
    except Exception as e:                    # 单本失败不该毁掉整批
        return {"pages": [], "stats": {**{k: meta[k] for k in ("path", "corpus_subject")},
                                       "error": f"{type(e).__name__}: {e}"}}


def cmd_extract(args: argparse.Namespace) -> int:
    import concurrent.futures as cf

    root = pathlib.Path(args.pdf_root)
    books = json.loads(pathlib.Path(args.inventory).read_text(encoding="utf-8"))
    jobs = [(str(root / b["path"]), {**b, "book": pathlib.Path(b["path"]).stem})
            for b in books]
    missing = [j for j, _ in jobs if not pathlib.Path(j).is_file()]
    if missing:
        print(f"⚠️ {len(missing)}/{len(jobs)} 个 PDF 不存在，先跑下载。例如 {missing[:2]}")
    jobs = [j for j in jobs if pathlib.Path(j[0]).is_file()]

    out = pathlib.Path(args.out)
    (out / "text").mkdir(parents=True, exist_ok=True)
    stats_path = out / "pdf-stats.jsonl"
    done: set[str] = set()
    if stats_path.is_file():
        # ⚠️ split("\n") 而不是 splitlines()：splitlines 会在 U+2028 等处断行，
        #    而 PDF 抽出的教材正文里确实有这些字符。
        for line in stats_path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                done.add(json.loads(line)["path"])
    jobs = [j for j in jobs if j[1]["path"] not in done]
    print(f"待抽 {len(jobs)} 本（已完成 {len(done)} 本，跳过）；jobs={args.jobs}")

    n_done = 0
    with cf.ProcessPoolExecutor(max_workers=args.jobs) as ex, \
            stats_path.open("a", encoding="utf-8", newline="\n") as sf:
        for res in ex.map(_one, jobs):
            st = res["stats"]
            sf.write(json.dumps(st, ensure_ascii=False) + "\n")
            sf.flush()
            if res["pages"]:
                subj = res["pages"][0]["subject"]
                with (out / "text" / f"{subj}.jsonl").open("a", encoding="utf-8",
                                                           newline="\n") as pf:
                    for p in res["pages"]:
                        pf.write(json.dumps(p, ensure_ascii=False) + "\n")
            n_done += 1
            if n_done % 20 == 0:
                print(f"  已抽 {n_done}/{len(jobs)}", flush=True)
    print(f"抽取完成 {n_done} 本 → {out}")
    return 0


def iter_pages(src: str | pathlib.Path) -> Iterator[dict]:
    """逐页产出 ``{subject, text, book, page}``（按学科文件名排序，顺序可复现）。"""
    for f in sorted(pathlib.Path(src, "text").glob("*.jsonl")):
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)


def shingles(text: str, n: int) -> Iterator[str]:
    """连续 ``n`` 字窗口（跨标点、不切词）。与 ``research/k12_overlap.py`` 同口径。"""
    for i in range(max(len(text) - n + 1, 0)):
        yield text[i: i + n]


def load_guard(path: str | pathlib.Path) -> set[str]:
    """把评测集题面的**全部 n 字窗口**装成集合，用于剔除重叠文档。

    ⚠️ 守卫集存的是原文而不是哈希，所以命中是拿**子串相等**判的，不是拿哈希赌。
    实测 C-Eval 全量 + CMMLU 全量 + notes-probe 共 70,897 条文本
    → 1,553,974 个 12 字窗口，守卫文件约 8 MB。
    """
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    n = int(payload["ngram"])
    out: set[str] = set()
    for r in payload["refs"]:
        out.update(shingles(r["text"], n))
    return out


def guard_hit(text: str, guard: set[str], n: int) -> str | None:
    """返回第一个命中的窗口（没有则 None）。命中即整篇丢弃 —— 不做局部切除。"""
    for s in shingles(text, n):
        if s in guard:
            return s
    return None


def cmd_build(args: argparse.Namespace) -> int:
    from data.pipeline import CorpusSpec, doc_id, normalize, stage_sample

    guard = load_guard(args.guard) if args.guard else set()
    n_guard = args.ngram
    seen: set[int] = set()
    per_subject: dict[str, dict] = {}
    books: dict[str, set[str]] = {}
    counters = Counter()
    guard_drops: list[dict] = []
    kept_docs: list[str] = []

    for rec in iter_pages(args.src):
        subj = rec["subject"]
        bucket = per_subject.setdefault(
            subj, {"docs": 0, "chars": 0, "bytes": 0, "books": 0,
                   "dropped_short": 0, "dropped_dup": 0, "dropped_guard": 0})
        books.setdefault(subj, set()).add(rec["book"])
        text = normalize(rec["text"])
        if len(text) < args.min_chars:
            counters["too_short"] += 1
            bucket["dropped_short"] += 1
            continue
        if guard:
            hit = guard_hit(text, guard, n_guard)
            if hit is not None:
                counters["guard_hits"] += 1
                bucket["dropped_guard"] += 1
                guard_drops.append({"subject": subj, "book": rec["book"],
                                    "page": rec["page"], "shingle": hit})
                continue
        h = doc_id(text)
        if h in seen:
            counters["duplicates"] += 1
            bucket["dropped_dup"] += 1
            continue
        seen.add(h)
        bucket["docs"] += 1
        bucket["chars"] += len(text)
        bucket["bytes"] += len(text.encode("utf-8"))
        counters["docs_kept"] += 1
        counters["chars_kept"] += len(text)
        counters["bytes_kept"] += len(text.encode("utf-8"))
        kept_docs.append(text)

    for subj, s in books.items():
        per_subject[subj]["books"] = len(s)

    spec = CorpusSpec(
        source="RainPPR/china-textbook-2021-hf (教育部审定中小学教科书)",
        target_tokens=args.target_tokens, val_frac=args.val_frac, seed=42,
        min_chars=0, shard_chars=args.shard_chars, dedup=False,
        sources=["china-textbook-2021"], tier="main",
    )
    print(f"层级 {spec.tier} / corpus_version = {spec.version()}")
    for s in sorted(per_subject):
        b = per_subject[s]
        print(f"  {s:<5} {b['books']:>3} 本 {b['docs']:>6} 篇 {b['chars']:>10,} 字"
              f"（弃短 {b['dropped_short']:,} / 重复 {b['dropped_dup']:,}）")
    manifest = stage_sample(iter(kept_docs), args.out, spec, progress_every=0)

    report = {
        "corpus": str(args.out), "corpus_version": manifest.corpus_version,
        "source": spec.source, "sources": spec.sources, "tier": spec.tier,
        "min_chars": args.min_chars,
        "filters_applied_upstream": ["normalize", "min_chars", "guard(12-gram)", "dedup(doc_id)"],
        "guard": {"file": str(args.guard) if args.guard else None,
                  "ngram": n_guard, "n_guard_shingles": len(guard),
                  "docs_dropped": len(guard_drops),
                  "examples": guard_drops[:20]},
        "counters": dict(counters),
        "per_subject": {k: per_subject[k] for k in sorted(per_subject)},
        "manifest_stats": manifest.stats,
    }
    if args.report:
        pathlib.Path(args.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8", newline="\n")
        print(f"已写 {args.report}")
    tot = sum(v["chars"] for v in per_subject.values())
    print(f"合计 {sum(v['docs'] for v in per_subject.values()):,} 篇 / {tot:,} 字")
    print(json.dumps(manifest.stats["counters"], ensure_ascii=False))
    print(f"恒等式核对 sum(per_subject.chars)={tot:,} vs "
          f"manifest.chars_kept={manifest.stats['counters']['chars_kept']:,}")
    return 0


def main() -> int:
    from console_utf8 import enable_utf8_output

    enable_utf8_output()
    p = argparse.ArgumentParser(description="K-12 教材 PDF → 多学科混排语料域")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract", help="PDF → 逐页文本（每学科一个 jsonl）")
    e.add_argument("--pdf-root", required=True)
    e.add_argument("--inventory", required=True, help="download_list.json")
    e.add_argument("--out", required=True)
    e.add_argument("--jobs", type=int, default=16)
    e.set_defaults(func=cmd_extract)

    b = sub.add_parser("build", help="逐页 jsonl → corpus/k12-mix")
    b.add_argument("--src", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--report", default=None)
    b.add_argument("--guard", default=None,
                   help="research/k12_overlap.py guard 产出的 json.gz：含任一句评测集"
                        "12 字窗口的整页会被丢弃")
    b.add_argument("--ngram", type=int, default=12)
    b.add_argument("--target-tokens", type=int, default=200_000_000,
                   help="stage_sample 的字符预算上限；本流程喂进去的全部页都应低于它")
    b.add_argument("--val-frac", type=float, default=0.02)
    b.add_argument("--min-chars", type=int, default=200)
    b.add_argument("--shard-chars", type=int, default=30_000_000)
    b.set_defaults(func=cmd_build)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
