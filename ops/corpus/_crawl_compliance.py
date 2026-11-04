#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""抓国际合规公开文档 → compliance_en 语料（用户 2026-11-01 批准）。

来源（全部官方公开、免费）
------------------------
* GDPR 全文（EUR-Lex）
* FCPA 资源指南（US DOJ）
* FinCEN AML/BSA 指引
* Basel III 框架（BIS）
* SEC 10-K 抽样（EDGAR full-text 不开放批量，这里用 company facts 的文本摘要 + 若干 10-K 正文链接）

做法：URL 列表 → 下载（PDF 用 pymupdf 抽文本层，HTML 去标签）→ 清洗 → 分词 → bin。
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import time

OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/compliance_en")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
UA = {"User-Agent": "Mozilla/5.0 (corpus research)"}

URLS = [
    # GDPR / 欧盟
    ("gdpr", "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679"),
    ("ai_act", "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689"),
    # 美国 DOJ
    ("fcpa_guide", "https://www.justice.gov/criminal/criminal-fraud/file/1292051/dl"),
    ("doj_compliance", "https://www.justice.gov/criminal/criminal-fraud/page/file/937501/dl"),
    # FinCEN
    ("fincen_aml", "https://www.fincen.gov/resources/statutes-regulations/guidance"),
    # BIS / Basel
    ("basel_iii", "https://www.bis.org/publ/bcbs189.pdf"),
    ("basel_iv", "https://www.bis.org/bcbs/publ/d424.pdf"),
    # SEC
    ("sec_sox", "https://www.sec.gov/about/laws/soa2002.pdf"),
    ("sec_10k_sample", "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm"),
]


def get(url: str) -> bytes:
    dst = pathlib.Path("/tmp/_cmp.bin")
    for _ in range(3):
        subprocess.run(["curl", "-sL", "--retry", "2", "--max-time", "180",
                        "-A", UA["User-Agent"], "-o", str(dst), url], check=False)
        if dst.is_file() and dst.stat().st_size > 5000:
            b = dst.read_bytes()
            dst.unlink(missing_ok=True)
            return b
        time.sleep(2)
    return b""


def html_text(raw: bytes) -> str:
    t = raw.decode("utf-8", errors="ignore")
    t = re.sub(r"<script.*?</script>|<style.*?</style>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<br\s*/?>|</p>|</div>|</li>|</h\d>", "\n", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"&nbsp;|&amp;|&lt;|&gt;", " ", t)
    return re.sub(r"[ \t]{2,}", " ", t)


def pdf_text(raw: bytes) -> str:
    import pymupdf as fitz
    p = pathlib.Path("/tmp/_cmp.pdf")
    p.write_bytes(raw)
    d = fitz.open(p)
    t = "\n".join(d[i].get_text("text") or "" for i in range(d.page_count))
    d.close()
    p.unlink(missing_ok=True)
    return t


def clean(t: str) -> str:
    lines = [ln.strip() for ln in t.splitlines()]
    lines = [ln for ln in lines if len(ln) > 20]
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(lines)).strip()


def main() -> int:
    import numpy as np
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(TOK)
    OUT.mkdir(parents=True, exist_ok=True)
    fh = open(OUT / "compliance_en-000.bin", "wb")
    tokens = docs = 0
    meta = {}
    for name, url in URLS:
        raw = get(url)
        if not raw:
            print(f"  {name}: 下载失败", flush=True)
            continue
        text = pdf_text(raw) if raw[:4] == b"%PDF" else html_text(raw)
        text = clean(text)
        if len(text) < 2000:
            print(f"  {name}: 文本太短（{len(text)}）", flush=True)
            continue
        ids = tk.encode(text).ids
        for i in range(0, len(ids), 4096):
            seg = ids[i:i + 4096]
            fh.write(np.asarray([1] + seg, dtype=np.uint16).tobytes())
            tokens += len(seg) + 1
        docs += 1
        meta[name] = {"chars": len(text), "tokens": len(ids), "url": url}
        print(f"  {name}: {len(text):,} 字 · {len(ids):,} token", flush=True)
        time.sleep(1.5)
    fh.close()
    st = {"profile": "compliance_en", "docs": docs, "tokens": tokens,
          "shards": [{"file": "compliance_en-000.bin", "tokens": tokens}], "items": meta}
    (OUT / "state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {tokens:,} token · {docs} 份 → {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
