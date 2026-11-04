#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""经 hf-mirror **直链**下载已清洗中文语料并分词成 bin。

为什么不用 `hf_hub_download`
---------------------------
本机 `huggingface_hub` 解析镜像重定向失败（`LocalEntryNotFoundError`，2026-10-31 07:57 实测），
但**直链 HTTPS 一直是通的**（LeetCode 那次就是这么拉的）。所以这里：
    1. 先打 `https://hf-mirror.com/api/datasets/<repo>` 拿文件清单；
    2. 再 `resolve/main/<file>` 流式下载；
    3. 边下边分词，落 uint16 bin（EOS=1 前缀、4096 token 切块）。

用法
----
    python ops/corpus/_fetch_zh_via_http.py --repo opencsg/chinese-fineweb-edu --parts 2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import urllib.request

MIRROR = "https://hf-mirror.com"
UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}
EOS = 1
TOK = r"checkpoints\_sft250m\n336\tokenizer65k\tokenizer.json"


def api_files(repo: str) -> list[str]:
    url = f"{MIRROR}/api/datasets/{repo}"
    d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read())
    return [s["rfilename"] for s in d.get("siblings", [])]


def download(repo: str, name: str, dst: pathlib.Path) -> pathlib.Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        return dst
    url = f"{MIRROR}/datasets/{repo}/resolve/main/{name}"
    t0 = time.time()
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, \
            open(dst, "wb") as f:
        n = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            n += len(b)
    print(f"  {name} → {n / 1e6:.0f} MB · {time.time() - t0:.0f}s · "
          f"{n / 1e6 / max(time.time() - t0, 1e-9):.1f} MB/s", flush=True)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="opencsg/chinese-fineweb-edu")
    ap.add_argument("--parts", type=int, default=2)
    ap.add_argument("--out", default=r"D:\_fetch\zh_edu")
    ap.add_argument("--profile", default="zh_edu")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--keep-parquet", action="store_true")
    args = ap.parse_args()

    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    out = pathlib.Path(args.out)
    raw = out / "_raw"
    out.mkdir(parents=True, exist_ok=True)

    files = [f for f in api_files(args.repo) if f.endswith(".parquet")]
    files.sort()
    #: 优先 data/ 顶层分片；没有再退回排序后的头几个
    pick = [f for f in files if f.startswith("data/")][: args.parts] or files[: args.parts]
    print(f"{args.repo}: {len(files)} 个 parquet，取 {len(pick)} 个")

    tk = Tokenizer.from_file(TOK)
    fh = open(out / f"{args.profile}-000.bin", "wb")
    tokens = docs = chars = 0
    for f in pick:
        local = download(args.repo, f, raw / f.replace("/", "__"))
        pf = pq.ParquetFile(local)
        cols = set(pf.schema_arrow.names)
        col = next((c for c in ("text", "content", "raw_content") if c in cols), None)
        if col is None:
            print(f"  跳过 {f}：无正文列 {sorted(cols)[:6]}")
            continue
        for batch in pf.iter_batches(batch_size=2000, columns=[col]):
            for txt in batch.column(0).to_pylist():
                if not txt or len(txt) < 200:
                    continue
                chars += len(txt)
                ids = tk.encode(txt).ids
                if len(ids) < 40:
                    continue
                for i in range(0, len(ids), args.chunk):
                    seg = ids[i:i + args.chunk]
                    fh.write(np.asarray([EOS] + seg, dtype=np.uint16).tobytes())
                    tokens += len(seg) + 1
                    docs += 1
        print(f"  已处理 {f} · 累计 {tokens / 1e6:.1f}M token", flush=True)
        if not args.keep_parquet:
            local.unlink(missing_ok=True)
    fh.close()

    state = {"profile": args.profile, "repo": args.repo, "parts": pick, "docs": docs,
             "tokens": tokens, "chars": chars,
             "shards": [{"file": f"{args.profile}-000.bin", "tokens": tokens}],
             "eos": EOS, "chunk": args.chunk,
             "note": "已过滤的中文网页语料（chinese-fineweb-edu），EOS 前缀"}
    (out / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {tokens:,} token / {docs:,} 块 · {chars:,} 字符 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
