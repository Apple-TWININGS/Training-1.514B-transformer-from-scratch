#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""给 051 切一份**小而杂**的预训练切片（60M 模型的底子）。

为什么要这一步
--------------
051 上没有任何语料，而笔记本上行只有 0.03–0.3 MB/s。全量 v20（19 GB）传不动，
但 60M 模型不需要那么多：150 MB 文本 ≈ 75 M token，够 60M 模型跑 1 个 epoch。

混什么（按 token 大致均衡，避免又训出偏科）
    mnbvc-big        中文网页/论坛   50 MB
    小模型语料/out    已有 SFT 原文   20 MB（让它先见过问答格式）
    corpus/wiki-330m 中文百科        30 MB
    corpus/md-mix-slice 文档混合     30 MB
    docs/sft/buckets 各桶抽样        20 MB（同一批数据的"见过"版本）
切片做法：按行读、拼到目标字节就停，输出到 D:\\_a800_pack\\corpus_mix.txt

产物
----
    D:\\_a800_pack\\corpus_mix.txt      约 150 MB 纯文本
    D:\\_a800_pack\\corpus_mix.plan.md  每块取了多少
"""
from __future__ import annotations

import json
import pathlib

OUTDIR = pathlib.Path(r"D:\_a800_pack")
OUT = OUTDIR / "corpus_mix.txt"
PLAN = OUTDIR / "corpus_mix.plan.md"

ROOT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
#: (源文件/目录, 目标字节, 说明)
SOURCES = [
    (ROOT / "corpus" / "mnbvc-big" / "raw", 50 * 1024**2, "中文网页/论坛（mnbvc）"),
    (ROOT / "corpus" / "wiki-330m", 30 * 1024**2, "中文百科"),
    (ROOT / "corpus" / "md-mix-slice" / "raw", 30 * 1024**2, "文档/书籍混合"),
    (ROOT / "小模型语料" / "out", 20 * 1024**2, "已有 SFT 原文（见格式）"),
    (ROOT / "docs" / "sft" / "buckets", 20 * 1024**2, "本次 SFT 桶抽样"),
]


def take_text_files(p: pathlib.Path, want: int, fh) -> tuple[int, list[str]]:
    """从目录/文件里按行读，凑够 want 字节。返回 (实取字节, 用到的文件)。"""
    used, got = [], 0
    files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
    for q in files:
        if got >= want:
            break
        if q.suffix.lower() not in (".txt", ".jsonl", ".json", ".md"):
            continue
        try:
            with open(q, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if q.suffix in (".jsonl", ".json"):
                        # JSON 行里把 answer/正文抠出来，别把字段名喂进去
                        try:
                            d = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(d, str):        # 纯字符串行（有些 txt 后缀是 .json）
                            text = d
                        elif isinstance(d, dict):
                            text = " ".join(str(d.get(k) or "") for k in
                                            ("prompt", "answer", "text", "content", "output"))
                        else:
                            continue
                    else:
                        text = line
                    text = text.strip()
                    if len(text) < 40:
                        continue
                    fh.write(text + "\n")
                    got += len(text.encode("utf-8")) + 1
                    if got >= want:
                        break
        except OSError:
            continue
        used.append(q.name)
    return got, used


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(OUT, "w", encoding="utf-8") as fh:
        for src, want, desc in SOURCES:
            if not src.exists():
                rows.append((desc, 0, 0, "缺"))
                continue
            got, files = take_text_files(src, want, fh)
            rows.append((desc, want, got, f"{len(files)} 个文件"))
            print(f"  {desc:<28}{got / 1e6:>7.1f} MB / 目标 {want / 1e6:.0f} MB")
            if got < want * 0.5:
                print(f"    ⚠️ {src} 只取到 {got / 1e6:.1f} MB")
    size = OUT.stat().st_size
    lines = ["# 051 预训练切片", "", f"`{OUT.name}` · {size / 1e6:.1f} MB ≈ "
             f"{size / 1e6 / 2:.0f}M token（中文约 2 字节/token）", "",
             "| 来源 | 目标 | 实取 | 文件 |", "|---|---|---|---|"]
    for desc, want, got, note in rows:
        lines.append(f"| {desc} | {want / 1e6:.0f} MB | {got / 1e6:.1f} MB | {note} |")
    PLAN.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n合计 {size / 1e6:.1f} MB → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
