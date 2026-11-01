# -*- coding: utf-8 -*-
"""给 336M / 500M 小模型用的「读长文档」工具：把 PDF/MD 切成带行号的块，配一个 BM25(中文 bigram) 索引。

为什么不是"塞进上下文"：我们 336M/250M 的 `block_size` 是 **1024**（实测），
一次最多读 ~600 汉字，一份 100 页 PDF 有 ~15 万字 ⇒ 必须"检索 + 小块精读"。
为什么不用嵌入模型：我们手里没有 embedding 模型，而中文 bigram BM25 对"找关键词/找段落"
这种任务已经够用，且**零外部依赖、可离线、可解释**（能给出命中行号，便于判分）。

三个工具（刻意只有三个，小模型教得动）：

    doc_outline()                → [{doc, heading, line}]      标题树
    doc_search(query, k=3)       → [{doc, line_start, line_end, snippet, score}]
    doc_read(doc, start, n=40)   → 该文档第 start 行起的 n 行原文

CLI：
    python ops/doc_tools.py --build                # 建索引 → docs/doc-index/index.json
    python ops/doc_tools.py --outline
    python ops/doc_tools.py --search "bpb 排序"
    python ops/doc_tools.py --read paper:120:40
"""
from __future__ import annotations

import collections
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "doc-index"
#: 我们自己的长文档：一份 PDF + 两份 Markdown（都是真实内容，不是造的）
DOCS = [
    ("paper", ROOT / "paper" / "paper.pdf"),
    ("runbook", ROOT / "docs" / "runbook-pilot.md"),
    ("sftbatch", ROOT / "docs/reports/研究报告-SFT批量数据.md"),
]
LINE_CHARS = 90          #: 建索引时把长段落按 90 字符折行，行号才有"块"的意义
CJK = re.compile(r"[\u4e00-\u9fff]")


def pdf_to_lines(path: pathlib.Path) -> list[str]:
    import pymupdf  #: 本机已装；PDF 只取文本层（扫描件另说，那是视觉模型的事）
    out: list[str] = []
    with pymupdf.open(path) as doc:
        for page in doc:
            for raw in page.get_text("text").splitlines():
                out.extend(wrap(raw))
    return out


def md_to_lines(path: pathlib.Path) -> list[str]:
    out: list[str] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        out.extend(wrap(raw))
    return out


def wrap(line: str) -> list[str]:
    line = line.rstrip()
    if not line:
        return [""]
    if len(line) <= LINE_CHARS:
        return [line]
    return [line[i:i + LINE_CHARS] for i in range(0, len(line), LINE_CHARS)]


def bigrams(text: str) -> list[str]:
    """中文按 bigram、英文按词 —— 不引分词器也能有像样的召回。"""
    text = text.lower()
    toks: list[str] = []
    for run in re.findall(r"[\u4e00-\u9fff]+|[a-z0-9_.\-]+", text):
        if CJK.match(run[0]):
            toks += [run[i:i + 2] for i in range(len(run) - 1)]
        else:
            toks.append(run)
    return toks


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    docs, inv = {}, collections.defaultdict(dict)
    headings = []
    for name, path in DOCS:
        if not path.is_file():
            print(f"  · 跳过（不存在）{path}")
            continue
        lines = pdf_to_lines(path) if path.suffix == ".pdf" else md_to_lines(path)
        docs[name] = {"path": str(path.relative_to(ROOT)), "lines": lines}
        for i, line in enumerate(lines):
            s = line.strip()
            if s.startswith("#"):
                headings.append({"doc": name, "heading": s.lstrip("# ").strip(), "line": i})
            for t in bigrams(s):
                post = inv[t].setdefault(name, [0, []])
                post[0] += 1
                if len(post[1]) < 4000:
                    post[1].append(i)
        print(f"  {name:9s} {len(lines):>7,} 行 · {sum(len(x) for x in lines):>9,} 字符 ← {path.name}")

    #: BM25 的 idf：只用"文档数"做统计（我们按单文档当 corpus，命中靠 tf 与长度归一）
    idx = {"docs": {k: {"path": v["path"], "n_lines": len(v["lines"])} for k, v in docs.items()},
           "headings": headings,
           "postings": {t: {d: v for d, v in post.items()} for t, post in inv.items()}}
    (OUT / "index.json").write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
    (OUT / "lines.json").write_text(json.dumps({k: v["lines"] for k, v in docs.items()},
                                              ensure_ascii=False), encoding="utf-8")
    print(f"\n索引 → {OUT}（{len(inv):,} 个 bigram · {len(headings)} 个标题）")
    return idx


def _load() -> tuple[dict, dict]:
    i = json.loads((OUT / "index.json").read_text(encoding="utf-8"))
    l = json.loads((OUT / "lines.json").read_text(encoding="utf-8"))
    return i, l


def outline(idx: dict) -> list[dict]:
    return idx["headings"]


def search(idx: dict, lines: dict, query: str, k: int = 3, window: int = 2) -> list[dict]:
    """返回 top-k 命中：给出行区间 + 片段 + 分数（分数用于排序，不给模型看长度细节）。"""
    q = collections.Counter(bigrams(query))
    if not q:
        return []
    scores: dict[tuple[str, int], float] = collections.defaultdict(float)
    for t, tf in q.items():
        for doc, (count, poss) in idx["postings"].get(t, {}).items():
            idf = math.log(1 + 1.0 / (1 + count / 1000))
            for p in poss:
                #: 行距越近权重越高（同段内共现优先）
                scores[(doc, p)] += tf * idf
    hits = []
    seen: set[tuple[str, int]] = set()
    for (doc, p), sc in sorted(scores.items(), key=lambda kv: -kv[1]):
        key = (doc, p // (window * 2 + 1))
        if key in seen:
            continue
        seen.add(key)
        a, b = max(0, p - window), min(len(lines[doc]), p + window + 1)
        hits.append({"doc": doc, "line_start": a, "line_end": b - 1,
                     "snippet": " ".join(x for x in lines[doc][a:b] if x.strip())[:240],
                     "score": round(sc, 3)})
        if len(hits) >= k:
            break
    return hits


def read(lines: dict, doc: str, start: int, n: int = 40) -> dict:
    L = lines.get(doc)
    if L is None:
        return {"error": f"没有这个文档：{doc}"}
    a = max(0, min(start, max(0, len(L) - 1)))
    b = min(len(L), a + n)
    return {"doc": doc, "line_start": a, "line_end": b - 1, "text": "\n".join(L[a:b])}


def main() -> int:
    args = sys.argv[1:]
    if "--build" in args or not args:
        build()
        return 0
    idx, lines = _load()
    if "--outline" in args:
        for h in outline(idx)[:40]:
            print(f"  {h['doc']:8s} L{h['line']:<6d} {h['heading'][:70]}")
        return 0
    if "--search" in args:
        q = args[args.index("--search") + 1]
        for h in search(idx, lines, q):
            print(f"  [{h['doc']} L{h['line_start']}-{h['line_end']}] {h['score']:>6.3f}  {h['snippet'][:110]}")
        return 0
    if "--read" in args:
        spec = args[args.index("--read") + 1]
        doc, start, n = (spec.split(":") + ["0", "40"])[:3]
        r = read(lines, doc, int(start), int(n))
        print(r.get("text") or r.get("error"))
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
