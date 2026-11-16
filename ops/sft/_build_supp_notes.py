# -*- coding: utf-8 -*-
"""补「技术笔记」桶：学堂在线 60 篇 + B站专栏 8 篇（2026-11-16）

源：
  C:\\技术笔记\\xuetangx\\docs\\*.md   （60 篇，2.6 MB，课程/面试问答体）
  D:\\B站专栏 自己整理\\*.md            （8 篇，0.9 MB，学科核心笔记）

做法：按 markdown 标题切节，每节生成两条：
  ① 问：<文档名> 里「<小节标题>」讲了什么？\n答：<正文>
  ② 请讲解：<小节标题>。\n答：<正文>
正文裁到 900 字（SFT 一条别太长），过短的节（<150 字）跳过。

输出：E:\\corpus_local\\小模型语料\\out\\sft_notes_supp.jsonl
"""
from __future__ import annotations

import json
import pathlib
import re

SOURCES = [
    pathlib.Path(r"C:\技术笔记\xuetangx\docs"),
    pathlib.Path(r"D:\B站专栏 自己整理"),
]
OUT = pathlib.Path(r"E:\corpus_local\小模型语料\out\sft_notes_supp.jsonl")

HEAD = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
MAX_ANS = 900


def clean_head(h: str) -> str:
    h = h.strip().strip("#").strip()
    h = h.replace("**", "").replace("`", "").replace("__", "")
    h = h.replace("→", " - ").replace("|", " ")
    return h.strip(" ：:-")[:60]


def clean_body(b: str) -> str:
    lines = []
    for raw in b.splitlines():
        line = raw.strip()
        if not line:
            continue
        #: 去掉引用符、表格行、纯图片、纯链接
        line = line.lstrip("> ").strip()
        if line.startswith("|") or line.startswith("![") or line.startswith("[!"):
            continue
        if re.fullmatch(r"[-=]{3,}", line):
            continue
        if line.count("http") > 1:
            continue
        line = line.replace("**", "").replace("`", "")
        lines.append(line)
    return "\n".join(lines)


def sections(path: pathlib.Path) -> list[tuple[str, str, str]]:
    """返回 [(文档名, 小节标题, 正文)]"""
    text = path.read_text(encoding="utf-8", errors="replace")
    doc = path.stem
    out = []
    cur_head, buf = doc, []
    for line in text.splitlines():
        m = HEAD.match(line)
        if m:
            body = clean_body("\n".join(buf))
            if len(body) >= 150:
                out.append((doc, cur_head, body))
            cur_head, buf = clean_head(m.group(2)), []
        else:
            buf.append(line)
    body = clean_body("\n".join(buf))
    if len(body) >= 150:
        out.append((doc, cur_head, body))
    return out


def main() -> int:
    rows, seen = [], set()
    for src in SOURCES:
        if not src.is_dir():
            print(f"[跳过] {src}")
            continue
        files = sorted(src.rglob("*.md"))
        print(f"{src}: {len(files)} 篇")
        for p in files:
            try:
                secs = sections(p)
            except Exception as exc:  # noqa: BLE001
                print(f"  [跳过] {p.name}：{type(exc).__name__}")
                continue
            for doc, head, body in secs:
                ans = body[:MAX_ANS].rstrip()
                if len(ans) < 150:
                    continue
                for tmpl in (f"问：{doc} 里「{head}」讲了什么？\n答：",
                             f"请讲解：{head}。\n答："):
                    key = tmpl[:50] + ans[:50]
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append({"prompt": tmpl, "answer": ans, "tag": "notes"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n✅ {OUT.name}: {len(rows):,} 行 · {OUT.stat().st_size/1e6:.1f} MB")
    for r in rows[:2]:
        print("  样例:", r["prompt"][:70].replace("\n", " "), "→", r["answer"][:60])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
