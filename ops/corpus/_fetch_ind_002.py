#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""在 002 上拉印尼语并分词成 bin（按 1.5% 配额，约 309M token）。

来源：`HuggingFaceFW/fineweb-2` · `ind_Latn`（已实测 0.419 token/字符）
口径：uint16 LE · EOS=1 前缀 · 4096 token 切块 · 丢 <200 字符的样本
停止：累计 token ≥ 目标即停（默认 3.09e8）
"""
from __future__ import annotations

import argparse
import json
import pathlib
import urllib.request

MIRROR = "https://hf-mirror.com"
REPO = "HuggingFaceFW/fineweb-2"
UA = {"User-Agent": "Mozilla/5.0"}
EOS = 1
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"


def api_files() -> list[str]:
    url = f"{MIRROR}/api/datasets/{REPO}"
    d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read())
    return [s["rfilename"] for s in d.get("siblings", [])]


def download(name: str, dst: pathlib.Path) -> pathlib.Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size > 10_000_000:
        return dst
    url = f"{MIRROR}/datasets/{REPO}/resolve/main/{name}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, \
            open(dst, "wb") as f:
        n = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            n += len(b)
    print(f"  下载 {name} → {n / 1e6:.0f} MB", flush=True)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=309_000_000)
    ap.add_argument("--out", default="/root/autodl-tmp/corpus-v21/ind")
    ap.add_argument("--chunk", type=int, default=4096)
    args = ap.parse_args()

    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path("/tmp/ind_parts")
    tmp.mkdir(exist_ok=True)

    files = [f for f in api_files() if f.startswith("data/ind_Latn/train/")]
    files.sort()
    print(f"ind_Latn 分片 {len(files)} 个 · 目标 {args.target / 1e6:.0f}M token", flush=True)

    tk = Tokenizer.from_file(TOK)
    fh = open(out / "ind-000.bin", "wb")
    tokens = docs = chars = 0
    used = []
    for name in files:
        if tokens >= args.target:
            break
        p = download(name, tmp / name.replace("/", "__"))
        used.append(name)
        pf = pq.ParquetFile(p)
        col = "text" if "text" in set(pf.schema_arrow.names) else list(pf.schema_arrow.names)[0]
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
                if tokens >= args.target:
                    break
            if tokens >= args.target:
                break
        print(f"  {name} 处理完 · 累计 {tokens / 1e6:.1f}M token", flush=True)
        p.unlink(missing_ok=True)
    fh.close()

    state = {"profile": "ind", "repo": f"{REPO}/ind_Latn", "parts": used,
             "docs": docs, "tokens": tokens, "chars": chars,
             "shards": [{"file": "ind-000.bin", "tokens": tokens}],
             "eos": EOS, "chunk": args.chunk,
             "note": "印尼语网页（fineweb-2 ind_Latn），EOS 前缀"}
    (out / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {tokens:,} token · {chars:,} 字符 → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
