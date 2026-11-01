#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 `D:\\my_projects\\HTML` 里自己写的网页/笔记转成 SFT 笔记问答。

素材现状
--------
229 个文件 / 57.3 MB：127 个 .html、17 个 .md、10 个 .txt，其余是 PDF（真题/钢琴谱）、
.js（three.js 库）、图片和 mp4 —— 后几类不是知识正文，**跳过**。

为什么这批值得转
----------------
用户 2026-10-31：「D:\\my_projects\\HTML 这边还一堆」。这批在**预训练**里已经有了
（`my_docs` 指纹 4/4 命中），但 SFT 里一条都没有。它们是自写笔记，口气和知识密度都合适。

切分规则
--------
* .html：去 <script>/<style>，按 <h1>–<h4> 切段，每段 → `讲讲「标题」`；
* .md：按 `##` 切段；
* .txt：按空行切段，首行当标题；
* 段正文 < 120 字丢弃（导航条/目录页），> 1200 字截断。

产物
----
    docs/sft/buckets/sft_notes_html.jsonl
    docs/sft/buckets/_notes_html.md     （统计 + 抽样）
"""
from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(r"D:\my_projects\HTML")
OUT = pathlib.Path("docs/sft/buckets")
SKIP_DIR = {"lib", "node_modules", ".git", "images", "img", "assets"}
SKIP_EXT = {".js", ".css", ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".mp4", ".zip", ".docx"}
BAD = re.compile(r"https?://\S+")


def html_sections(p: pathlib.Path) -> list[tuple[str, str]]:
    h = p.read_text(encoding="utf-8", errors="replace")
    h = re.sub(r"<script.*?</script>", " ", h, flags=re.S | re.I)
    h = re.sub(r"<style.*?</style>", " ", h, flags=re.S | re.I)
    # 用标题切成块
    parts = re.split(r"<h([1-4])[^>]*>(.*?)</h\1>", h, flags=re.S | re.I)
    out = []
    if len(parts) < 4:
        body = re.sub(r"<[^>]+>", "\n", h)
        out.append((p.stem, body))
    else:
        for i in range(1, len(parts) - 2, 3):
            title = re.sub(r"<[^>]+>", "", parts[i + 1]).strip()
            body = re.sub(r"<[^>]+>", "\n", parts[i + 2])
            if title:
                out.append((title, body))
    return out


def md_sections(p: pathlib.Path) -> list[tuple[str, str]]:
    text = p.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"^#{1,4}\s*(.+)$", text, flags=re.M)
    if len(parts) < 3:
        return [(p.stem, text)]
    return [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]


def txt_sections(p: pathlib.Path) -> list[tuple[str, str]]:
    text = p.read_text(encoding="utf-8", errors="replace")
    chunks = [c.strip() for c in re.split(r"\n\s*\n", text) if len(c.strip()) > 120]
    out = []
    for c in chunks:
        first, _, rest = c.partition("\n")
        title = first.strip()[:40] if len(first.strip()) < 60 else c[:20].strip()
        out.append((title or p.stem, rest if rest.strip() else c))
    return out


def clean(body: str) -> str:
    body = BAD.sub("", body)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n{2,}", "\n", body)
    return body.strip()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, seen, per_file = [], set(), {}
    files = [p for p in ROOT.rglob("*")
             if p.is_file() and p.suffix.lower() in {".html", ".htm", ".md", ".txt"}
             and not (SKIP_DIR & set(p.parts)) and p.suffix.lower() not in SKIP_EXT]
    for p in sorted(files):
        suffix = p.suffix.lower()
        try:
            if suffix in (".html", ".htm"):
                segs = html_sections(p)
            elif suffix == ".md":
                segs = md_sections(p)
            else:
                segs = txt_sections(p)
        except Exception:  # noqa: BLE001
            continue
        got = 0
        for title, body in segs:
            body = clean(body)
            if len(body) < 120:
                continue
            key = (title[:40] + "|" + body[:60]).replace("\n", "")
            if key in seen:
                continue
            seen.add(key)
            rows.append({"prompt": f"讲讲「{title.strip()[:40]}」\n答：",
                         "answer": body[:1200], "tag": "notes_html",
                         "source": str(p.relative_to(ROOT))})
            got += 1
        if got:
            per_file[str(p.relative_to(ROOT))] = got

    with open(OUT / "sft_notes_html.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    L = sorted(len(r["answer"]) for r in rows)
    lines = ["# D:\\my_projects\\HTML → SFT 笔记问答", "",
             f"扫了 {len(files)} 个 html/md/txt，产出 **{len(rows)}** 段" +
             (f"，答案长度 min {L[0]} · 中位 {L[len(L)//2]} · max {L[-1]}" if L else ""), "",
             "| 文件 | 段数 |", "|---|---|"]
    for fn, n in sorted(per_file.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{fn}` | {n} |")
    (OUT / "_notes_html.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(rows)} 段 → {OUT / 'sft_notes_html.jsonl'}")
    for fn, n in sorted(per_file.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {n:>4} 段  {fn}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
