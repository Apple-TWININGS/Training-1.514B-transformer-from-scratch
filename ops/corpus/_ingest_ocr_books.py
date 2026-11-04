#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""把 OCR 出来的书**清洗后**并入 `books_zh`（方案 A）。

用户 2026-10-31：「一定要做好清洗 我看了 很多还是原始格式 带头和尾」

清洗项（`clean_text`）
---------------------
1. 去页码行（`12` / `- 12 -` / `第 12 页` / 罗马数字）
2. 去水印与推广行（微信公众号 / 扫码关注 / 免费下载 / http 链接）
3. 去目录点线行（`第一章 …… 12`）
4. 去**跨页重复行**（短行在全文出现 ≥3 次 ⇒ 页眉页脚）
5. 合并被硬换行切断的句子（上一行不以句末标点结尾就接上）
6. 去控制字符、压缩空白

质量闸：<1000 字丢 / 中文占比 <40% 丢 / 乱码率 >5% 丢 / 前 200 字去重
文言：虚词占比 ≥0.05 记为文言，桶内上限 30%
"""
from __future__ import annotations

import json
import pathlib
import re
from collections import Counter

SRC = pathlib.Path("/root/autodl-tmp/corpus-v21/books_zh_src")
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/books_zh")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"

PAGE_NO = re.compile(r"^\s*(?:[-—–]?\s*\d{1,4}\s*[-—–]?|第\s*\d{1,4}\s*页|[ivxlcIVXLC]{1,6})\s*$")
DOTS = re.compile(r"\.{4,}|…{3,}|·{4,}")
WATERMARKS = re.compile(r"(微信公众号|微信扫|扫码关注|水印|请关注|更多电子书|免费下载|"
                        r"本资料|仅供学习|禁止商用|校对[:：]|https?://|www\.)")
SENT_END = ("。", "！", "？", "；", "：", "”", "」", "』", "）", ")", ".", "!", "?", ";")
WENYAN = re.compile(r"[之乎者也矣焉曰其乃兮於]")
BAD = re.compile(r"[^\u4e00-\u9fff\w\s，。、；：？！“”‘’（）《》—…·,.;:?!()\[\]<>=+*/%#@$&~^|\\\-]")


def clean_text(raw: str) -> str:
    t = raw.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", t)
    lines = [ln.strip() for ln in t.split("\n")]
    lines = [ln for ln in lines if ln and not PAGE_NO.match(ln)
             and not WATERMARKS.search(ln) and not DOTS.search(ln)]
    c = Counter(ln for ln in lines if len(ln) <= 30)
    lines = [ln for ln in lines if not (len(ln) <= 30 and c[ln] >= 3)]
    merged: list[str] = []
    for ln in lines:
        if merged and merged[-1] and not merged[-1].endswith(SENT_END) and len(ln) > 8:
            merged[-1] += ln
        else:
            merged.append(ln)
    out = "\n\n".join(x for x in merged if len(x) >= 8)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def wenyan_ratio(t: str) -> float:
    return len(WENYAN.findall(t)) / max(len(t), 1)


def main() -> int:
    import numpy as np
    from tokenizers import Tokenizer

    files = sorted(SRC.rglob("*.txt"))
    if not files:
        print(f"没有找到 .txt（{SRC}）")
        return 1
    tk = Tokenizer.from_file(TOK)
    OUT.mkdir(parents=True, exist_ok=True)
    st_p = OUT / "state.json"
    st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {}
    tokens = int(st.get("tokens") or 0)
    chars = int(st.get("chars") or 0)
    docs = int(st.get("docs") or 0)
    classical = int(st.get("classical_tokens") or 0)
    cap = int(0.30 * max(tokens, 200_000_000))

    fh = open(OUT / "books_zh-001.bin", "wb")
    seen: set[str] = set()
    kept = dropped = 0
    for f in files:
        body = clean_text(f.read_text(encoding="utf-8", errors="ignore"))
        if len(body) < 1000:
            dropped += 1
            continue
        cjk = len(re.findall(r"[\u4e00-\u9fff]", body))
        if cjk / len(body) < 0.4 or len(BAD.findall(body)) / len(body) > 0.05:
            dropped += 1
            continue
        key = re.sub(r"\s+", "", body)[:200]
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        ids = tk.encode(body).ids
        if wenyan_ratio(body) >= 0.05:
            if classical + len(ids) > cap:
                dropped += 1
                continue
            classical += len(ids)
        for i in range(0, len(ids), 4096):
            seg = ids[i:i + 4096]
            fh.write(np.asarray([1] + seg, dtype=np.uint16).tobytes())
            tokens += len(seg) + 1
        chars += len(body)
        docs += 1
        kept += 1
    fh.close()
    st.update({"profile": "books_zh", "tokens": tokens, "chars": chars, "docs": docs,
               "classical_tokens": classical})
    shards = {s["file"]: s["tokens"] for s in (st.get("shards") or [])}
    shards["books_zh-001.bin"] = sum(1 for _ in open(OUT / "books_zh-001.bin", "rb")) // 2
    st["shards"] = [{"file": k, "tokens": v} for k, v in shards.items()]
    st_p.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"并入 {kept} 本（丢 {dropped}）· 累计 {tokens:,} token · "
          f"文言 {classical:,}（{classical / max(tokens, 1):.1%}）→ {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
