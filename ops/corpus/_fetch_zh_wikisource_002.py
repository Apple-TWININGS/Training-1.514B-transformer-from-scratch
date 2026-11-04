#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""下载中文维基文库 dump → 抽正文 → 分词成 bin（补 books_zh）。

背景
----
v21 配额里 `books_zh` 只有 0.096B token，而且现在靠 `md_book`（PDF 抽取）撑着，质量一般。
用户 2026-10-31：「中文书籍换更好的公版书源」→ 用 zh.wikisource（公版古籍 + 民国文献）。

流水线
------
1. 下载 `zhwikisource-latest-pages-articles.xml.bz2`（约 300–500 MB，支持断点续传）
2. 流式解 bz2 + 正则抽 `<text>`，去 wiki 标记（模板/链接/表格/文件/分类）
3. 过滤：<1000 字丢、中文占比 <40% 丢
4. 用 tokenizer65k 编码成 uint16 bin（EOS=1 前缀，4096 切块）
"""
from __future__ import annotations

import bz2
import json
import pathlib
import re
import urllib.request

URL = "https://dumps.wikimedia.org/zhwikisource/latest/zhwikisource-latest-pages-articles.xml.bz2"
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/books_zh_src")
BIN = pathlib.Path("/root/autodl-tmp/corpus-v21/books_zh")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
UA = {"User-Agent": "corpus-research/1.0"}


def download() -> pathlib.Path:
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / "zhwikisource.xml.bz2"
    have = dst.stat().st_size if dst.is_file() else 0
    req = urllib.request.Request(URL, headers=UA)
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=600) as r, open(dst, "ab") as f:
        total = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            total += len(b)
            if total % (50 << 20) < (1 << 20):
                print(f"  {total / 1e6:.0f} MB…", flush=True)
    print(f"  下载完成 {dst.stat().st_size / 1e6:.0f} MB（断点 {have / 1e6:.0f} MB）", flush=True)
    return dst


def strip_wiki(t: str) -> str:
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", t)
    t = re.sub(r"^\s*[|!].*$", "", t, flags=re.M)
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", t, flags=re.M)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


WENYAN = re.compile(r"[之乎者也矣焉曰其乃兮於]")


def wenyan_ratio(t: str) -> float:
    """文言浓度：虚词占比。>0.05 基本就是文言/半文言。"""
    return len(WENYAN.findall(t)) / max(len(t), 1)


def main() -> int:
    import numpy as np
    from tokenizers import Tokenizer

    dump = download()
    tk = Tokenizer.from_file(TOK)

    BIN.mkdir(parents=True, exist_ok=True)
    fh = open(BIN / "books_zh-000.bin", "wb")
    tokens = docs = chars = 0
    classical_tokens = 0
    CLASSICAL_CAP = int(0.30 * 200_000_000)   #: 桶目标约 0.2B，文言最多 30%
    buf, buf_len = [], 0
    pat = re.compile(r"<text[^>]*>(.*?)</text>", re.S)
    dec = bz2.BZ2Decompressor()
    raw = b""
    with open(dump, "rb") as f:
        while True:
            chunk = f.read(1 << 22)
            if not chunk:
                break
            try:
                raw += dec.decompress(chunk)
            except OSError:
                break
            if len(raw) < 8 << 20:
                continue
            try:
                text = raw.decode("utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                continue
            raw = raw[-1 << 16:]
            for m in pat.finditer(text):
                body = strip_wiki(m.group(1))
                if len(body) < 1000:
                    continue
                cjk = len(re.findall(r"[\u4e00-\u9fff]", body))
                if cjk / len(body) < 0.4:
                    continue
                wr = wenyan_ratio(body)
                ids = tk.encode(body).ids
                if wr >= 0.05:
                    if classical_tokens + len(ids) > CLASSICAL_CAP:
                        continue
                    classical_tokens += len(ids)
                chars += len(body)
                docs += 1
                for i in range(0, len(ids), 4096):
                    seg = ids[i:i + 4096]
                    fh.write(np.asarray([1] + seg, dtype=np.uint16).tobytes())
                    tokens += len(seg) + 1
            if docs % 2000 < 30 and docs:
                print(f"  已处理 {docs:,} 篇 · {tokens / 1e6:.1f}M token · {chars / 1e6:.0f}M 字", flush=True)
    fh.close()
    state = {"profile": "books_zh", "source": URL, "docs": docs,
             "classical_tokens": classical_tokens,
             "tokens": tokens, "chars": chars,
             "shards": [{"file": "books_zh-000.bin", "tokens": tokens}]}
    (BIN / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {tokens:,} token · {chars:,} 字 · {docs:,} 篇 → {BIN}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
