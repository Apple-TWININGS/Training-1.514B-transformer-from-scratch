#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""中文维基文库 → books_zh（走 HF parquet，不走 9 GB dump）。

为什么换源
----------
`dumps.wikimedia.org` 的 zhwikisource dump 是 **9 GB**，从国内只有 **7 KB/s**（要 15 天）。
HF 镜像上有同一份数据的 parquet（`wikimedia/wikisource` · `20231201.zh`，11 个分片），
之前下 fineweb-2 时实测 hf-mirror 是 **几十 MB/s**，几分钟就能拉完。

过滤
----
* <1000 字丢；中文占比 <40% 丢；
* **文言检测**：虚词（之乎者也矣焉曰其乃兮於）占比 ≥0.05 视为文言，
  文言部分最多占桶内 30%，超出就跳过（用户 2026-10-31：「古籍会伤害现代文吧」）。
"""
from __future__ import annotations

import json
import pathlib
import re
import urllib.request

REPO = "wikimedia/wikisource"
CONFIG = "20231201.zh"
N_SHARD = 11
OUT = pathlib.Path("/root/autodl-tmp/corpus-v21/books_zh")
TMP = pathlib.Path("/tmp/zhws")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
UA = {"User-Agent": "Mozilla/5.0"}
WENYAN = re.compile(r"[之乎者也矣焉曰其乃兮於]")
CLASSICAL_CAP = int(0.30 * 200_000_000)


def wenyan_ratio(t: str) -> float:
    return len(WENYAN.findall(t)) / max(len(t), 1)


def download(i: int) -> pathlib.Path:
    TMP.mkdir(parents=True, exist_ok=True)
    name = f"{CONFIG}/train-{i:05d}-of-{N_SHARD:05d}.parquet"
    dst = TMP / f"zh_{i}.parquet"
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        return dst
    url = f"https://hf-mirror.com/datasets/{REPO}/resolve/main/{name}"
    #: curl 也会被截断（实测 11 MB 只拿到 3 MB），所以用 -C - 循环续传到 PAR1 收尾
    import subprocess
    for _ in range(8):
        subprocess.run(["curl", "-sL", "-C", "-", "--retry", "3", "--max-time", "300",
                        "-o", str(dst), url], check=False)
        if dst.is_file() and dst.stat().st_size > 1_000_000:
            with open(dst, "rb") as f:
                f.seek(-4, 2)
                if f.read(4) == b"PAR1":
                    break
    print(f"  分片 {i} → {dst.stat().st_size / 1e6:.0f} MB", flush=True)
    return dst


def main() -> int:
    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(TOK)
    OUT.mkdir(parents=True, exist_ok=True)
    fh = open(OUT / "books_zh-000.bin", "wb")
    tokens = docs = chars = 0
    classical = 0
    for i in range(N_SHARD):
        p = download(i)
        pf = pq.ParquetFile(p)
        col = "text" if "text" in set(pf.schema_arrow.names) else "text"
        for batch in pf.iter_batches(batch_size=500, columns=[col]):
            for body in batch.column(0).to_pylist():
                if not body or len(body) < 1000:
                    continue
                cjk = len(re.findall(r"[\u4e00-\u9fff]", body))
                if cjk / len(body) < 0.4:
                    continue
                ids = tk.encode(body).ids
                if wenyan_ratio(body) >= 0.05:
                    if classical + len(ids) > CLASSICAL_CAP:
                        continue
                    classical += len(ids)
                chars += len(body)
                docs += 1
                for k in range(0, len(ids), 4096):
                    seg = ids[k:k + 4096]
                    fh.write(np.asarray([1] + seg, dtype=np.uint16).tobytes())
                    tokens += len(seg) + 1
        print(f"  分片 {i} 完成 · 累计 {tokens / 1e6:.1f}M token · 文言 {classical / 1e6:.1f}M",
              flush=True)
        p.unlink(missing_ok=True)
    fh.close()
    state = {"profile": "books_zh", "source": f"{REPO}/{CONFIG}", "docs": docs,
             "tokens": tokens, "chars": chars, "classical_tokens": classical,
             "shards": [{"file": "books_zh-000.bin", "tokens": tokens}]}
    (OUT / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {tokens:,} token · {chars:,} 字 · {docs:,} 篇 · 文言 {classical:,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
