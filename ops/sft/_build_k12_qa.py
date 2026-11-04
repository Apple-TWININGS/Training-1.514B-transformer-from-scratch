"""K12 教材（历史/地理/政治/美术/生物/物理/化学…）→ 长答案问答。

来源：`小模型语料/_k12_work/remote_out/text/<科目>.jsonl`
字段：subject / stage / version / book / page / text（**真实教材逐页文本**）

做法
----
1. 按 `book` 聚合页；页内按「第N课 / 第N章 / 一、二、」切节
2. 每节 ≥ 300 字才留（要的是"讲清楚"，不是零碎事实）
3. 问题用节标题造；**答案用教材原文**，不改写 —— 所以不会有幻觉
4. 清洗：去页眉页脚（同一本书里重复出现的短行）、去纯页码行、去 OCR 噪声
5. 去重：跨科目按「归一化标题 + 正文前 120 字」哈希

    python _build_k12_qa.py --src "小模型语料/_k12_work/remote_out/text" \
        --out docs/sft/buckets_final4/sft_k12_qa.jsonl
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re

MIN_CHARS = 300
HEAD = re.compile(r"^\s*(第\s*[0-9一二三四五六七八九十百]+\s*[课章节讲单元]|[一二三四五六七八九十]+、|\d+\.\d+\s)")
PAGENO = re.compile(r"^[\s\-–—]*\d{1,4}[\s\-–—]*$")


def clean(text: str, freq_lines: set[str]) -> str:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or PAGENO.match(s):
            continue
        if s in freq_lines:          #: 页眉/页脚/书名重复行
            continue
        if len(s) < 6 and not re.search(r"[\u4e00-\u9fff]{2,}", s):
            continue
        out.append(s)
    return "\n".join(out)


def split_sections(pages: list[str]) -> list[tuple[str, str]]:
    """把整本书的页拼起来，按「第N课/章」切节。"""
    book = "\n".join(pages)
    lines = book.splitlines()
    secs, title, buf = [], None, []
    for line in lines:
        s = line.strip()
        if HEAD.match(s) and len(s) <= 40:
            if title and buf:
                secs.append((title, "\n".join(buf).strip()))
            title, buf = s, []
        else:
            buf.append(line)
    if title and buf:
        secs.append((title, "\n".join(buf).strip()))
    return secs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-chars", type=int, default=MIN_CHARS)
    a = ap.parse_args()

    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    files = sorted(src.glob("*.jsonl"))
    print(f"科目文件 {len(files)} 个")

    rows, seen = [], set()
    stat = collections.Counter()
    per_subject = collections.Counter()

    for f in files:
        by_book: dict[str, list[str]] = collections.defaultdict(list)
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            by_book[d.get("book") or f.stem].append(d.get("text") or "")
        for book, pages in by_book.items():
            #: 高频短行 = 页眉页脚
            cnt = collections.Counter()
            for p in pages:
                for ln in p.splitlines():
                    s = ln.strip()
                    if 2 <= len(s) <= 30:
                        cnt[s] += 1
            thr = max(3, int(len(pages) * 0.3))
            freq = {k for k, v in cnt.items() if v >= thr}
            pages = [clean(p, freq) for p in pages]
            for title, body in split_sections(pages):
                stat["sections"] += 1
                if len(body) < a.min_chars:
                    stat["too_short"] += 1
                    continue
                h = hashlib.md5((re.sub(r"\s+", "", title) + body[:120]).encode()).hexdigest()
                if h in seen:
                    stat["dup"] += 1
                    continue
                seen.add(h)
                subj = json.loads(f.read_text(encoding="utf-8").splitlines()[0]).get("subject", f.stem) \
                    if f.stat().st_size else f.stem
                #: **prompt 必须带科目 + 书名 + 正文定位**：
                #: ① 不带书名 → 「第1课」在历史/生物间撞车
                #: ② 不带正文定位 → 同一单元被按页切成多段后标题全一样
                #: （这两点曾把 7,080 条砍到 1,974 条）
                subj_label = json.loads(f.read_text(encoding="utf-8").splitlines()[0]).get("subject", f.stem) \
                    if f.stat().st_size else f.stem
                head_hint = "".join(body.split())[:18]
                q = (f"《{book}》（{subj_label}教材）里，"
                     f"{title.lstrip('0123456789. ').strip()}——"
                     f"其中「{head_hint}…」这部分具体讲了什么？请完整讲清楚。")
                rows.append({"prompt": q, "answer": body[:3000],
                             "source": f"k12:{f.stem}:{book[:30]}",
                             "tag": "k12",
                             "reason": "K12 教材原文（抽节，未改写）"})
                stat["kept"] += 1
                per_subject[f.stem] += 1

    outp = pathlib.Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    lens = sorted(len(r["answer"]) for r in rows) if rows else [0]
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))]
    print(f"节 {stat['sections']:,} · 太短 {stat['too_short']:,} · 重复 {stat['dup']:,}")
    print(f"**保留 {stat['kept']:,} 条** · 答案 p50 {p(.5)} / p90 {p(.9)} 字")
    print("  按科目:", dict(per_subject.most_common(12)))
    print(f"→ {outp}  ({outp.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
