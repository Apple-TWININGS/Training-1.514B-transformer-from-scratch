"""把结构化知识文档（元宝整理的那种）转成**抽取式 Q&A**——零 API 成本。

思路
----
文档本身是分节的（`## 1.1 标准的定义` → 正文）。把「标题 → 问题」「正文 → 答案」，
就得到一批**答案是真内容、不是模型编的**问答对。不需要调任何 API。

为什么这样做而不是直接拿去预训练：元宝产出属于合成内容，按既定原则只进 SFT。
为什么不用大模型改写：改写会引入幻觉；抽取式的答案与原文逐字一致，可校验。

    python _build_extractive_qa.py --src "小模型语料/招投标、工程、GB标准" \
        --out docs/sft/buckets_final4/sft_extractive_oss.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re

#: 标题 → 问题的问法（按标题形态选）
Q_TEMPLATES = [
    ("解释一下{title}。", 1.0),
    ("关于「{title}」，具体内容是什么？", 1.0),
    ("请详细说明{title}。", 1.0),
]
MIN_ANSWER = 120          #: 答案太短的节不要（摘要性标题没内容）
MAX_ANSWER = 3000


def split_sections(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题切节，返回 [(标题, 正文)]。"""
    lines = text.splitlines()
    out, cur_title, buf = [], None, []
    for line in lines:
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            if cur_title and buf:
                out.append((cur_title, "\n".join(buf).strip()))
            cur_title, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    if cur_title and buf:
        out.append((cur_title, "\n".join(buf).strip()))
    return out


def clean_answer(body: str) -> str:
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    #: 去掉纯表格导航/目录行（那种"| --- |"占位很吵）
    lines = [l for l in body.splitlines() if l.strip() and not re.fullmatch(r"[|\-\s:]+", l)]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="extractive_oss")
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    files = sorted(src.rglob("*.md"))
    print(f"源文件 {len(files)} 个")
    rows, seen = [], set()
    stats = {"sections": 0, "kept": 0, "too_short": 0, "dup": 0}

    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        for title, body in split_sections(text):
            stats["sections"] += 1
            body = clean_answer(body)
            if len(body) < MIN_ANSWER:
                stats["too_short"] += 1
                continue
            body = body[:MAX_ANSWER]
            h = hashlib.md5((title + body[:200]).encode()).hexdigest()
            if h in seen:
                stats["dup"] += 1
                continue
            seen.add(h)
            q = Q_TEMPLATES[0][0].format(title=title.rstrip("：: "))
            rows.append({"prompt": q, "answer": body, "source": f"yuanbao:{f.stem}",
                         "tag": a.tag, "reason": "抽取式问答（答案=原文，未改写）",
                         "tokens_approx": len(body) // 2})
            stats["kept"] += 1

    outp = pathlib.Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    lens = sorted(len(r["answer"]) for r in rows) if rows else [0]
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))]
    print(f"节 {stats['sections']:,} · 太短丢弃 {stats['too_short']:,} · 重复 {stats['dup']:,}")
    print(f"**保留 {stats['kept']:,} 条** · 答案长度 p50 {p(.5)} / p90 {p(.9)} 字")
    print(f"→ {outp}  ({outp.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
