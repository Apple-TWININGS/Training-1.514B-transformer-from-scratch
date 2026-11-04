#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""从 HF 数据集抽文本 → 清洗 → 分词成 bin（通用抓取器）。

用法（002）：
    python _hf_to_bin.py --repo Dusker/chinese-laws-pretrain --profile law_zh \
        --out /root/autodl-tmp/corpus-v21/law_zh --max-tokens 500000000

特性
----
* 自动列出 parquet 文件、curl 下载（urllib 会截断）、PAR1 校验、跑完删除
* 清洗：页码/水印/重复短行/硬换行合并（与 OCR 书同一套）
* 文言检测（可选，默认关）：`--wenyan-cap`
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
from collections import Counter

UA = {"User-Agent": "Mozilla/5.0"}
PAGE_NO = re.compile(r"^\s*(?:[-—–]?\s*\d{1,4}\s*[-—–]?|第\s*\d{1,4}\s*页)\s*$")
WATERMARK = re.compile(r"(微信公众号|扫码关注|免责声明|仅供学习|https?://|www\.)")
SENT_END = ("。", "！", "？", "；", "：", "”", "」", ".", "!", "?", ";")
WENYAN = re.compile(r"[之乎者也矣焉曰其乃兮於]")


def clean(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", t)
    lines = [ln.strip() for ln in t.split("\n")]
    lines = [ln for ln in lines if ln and not PAGE_NO.match(ln) and not WATERMARK.search(ln)]
    c = Counter(ln for ln in lines if len(ln) <= 30)
    lines = [ln for ln in lines if not (len(ln) <= 30 and c[ln] >= 3)]
    merged: list[str] = []
    for ln in lines:
        if merged and merged[-1] and not merged[-1].endswith(SENT_END) and len(ln) > 8:
            merged[-1] += ln
        else:
            merged.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(x for x in merged if len(x) >= 8)).strip()


def files_of(repo: str) -> list[str]:
    import urllib.request
    d = json.loads(urllib.request.urlopen(
        urllib.request.Request(f"https://hf-mirror.com/api/datasets/{repo}",
                               headers=UA), timeout=90).read())
    sib = [s["rfilename"] for s in d.get("siblings", [])]
    return [s for s in sib if s.endswith(".parquet")]


def grab(repo: str, name: str, dst: pathlib.Path) -> pathlib.Path:
    url = f"https://hf-mirror.com/datasets/{repo}/resolve/main/{name}"
    for _ in range(6):
        subprocess.run(["curl", "-sL", "-C", "-", "--retry", "3", "--max-time", "600",
                        "-o", str(dst), url], check=False)
        if dst.is_file() and dst.stat().st_size > 100_000:
            with open(dst, "rb") as f:
                f.seek(-4, 2)
                if f.read(4) == b"PAR1":
                    return dst
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=500_000_000)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--max-files", type=int, default=12)
    a = ap.parse_args()

    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path("/tmp/hf_dl")
    tmp.mkdir(exist_ok=True)
    names = files_of(a.repo)
    print(f"{a.repo}: {len(names)} 个 parquet · 目标 {a.max_tokens / 1e6:.0f}M token", flush=True)

    tokens = docs = chars = 0
    fh = open(out / f"{a.profile}-000.bin", "wb")
    for name in names[: a.max_files]:
        if tokens >= a.max_tokens:
            break
        p = grab(a.repo, name, tmp / name.replace("/", "__"))
        if not p.is_file() or p.stat().st_size < 100_000:
            continue
        pf = pq.ParquetFile(p)
        cols = set(pf.schema_arrow.names)
        col = a.text_col if a.text_col in cols else sorted(cols)[0]
        for batch in pf.iter_batches(batch_size=500, columns=[col]):
            for body in batch.column(0).to_pylist():
                if not body:
                    continue
                body = clean(str(body))
                if len(body) < 200:
                    continue
                ids = tk.encode(body).ids
                for i in range(0, len(ids), 4096):
                    seg = ids[i:i + 4096]
                    fh.write(np.asarray([1] + seg, dtype=np.uint16).tobytes())
                    tokens += len(seg) + 1
                docs += 1
                chars += len(body)
            if tokens >= a.max_tokens:
                break
        p.unlink(missing_ok=True)
        print(f"  {name} · 累计 {tokens / 1e6:.1f}M token", flush=True)
    fh.close()
    st = {"profile": a.profile, "repo": a.repo, "docs": docs, "tokens": tokens,
          "chars": chars, "shards": [{"file": f"{a.profile}-000.bin", "tokens": tokens}]}
    (out / "state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {tokens:,} token · {docs:,} 篇 → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
