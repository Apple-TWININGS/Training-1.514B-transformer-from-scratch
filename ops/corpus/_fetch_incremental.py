#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""下载并分词：法律/工程增量（用户 2026-11-01 批准）。

来源
----
* `SDUIRLab/fuzi-mingcha-v1_0-pretrain-data`（511 个 jsonl）→ law_extra，抽 0.2B token
* `lumen-models/aec-rag-dataset`（1 个 json，英文工程合规）→ eng_spec
* `Qiaowenshu/bid-announcement-zh-v1.0`（parquet）→ bid_zh
* `acnul/Mining-Engineering-SFT`（parquet）→ eng_zh

文本字段自动探测：text/content/output/answer/instruction。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess

UA = {"User-Agent": "Mozilla/5.0"}
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
UA_SKIP = re.compile(r"(微信公众号|扫码关注|https?://|www\.)")


def siblings(repo: str) -> list[str]:
    import urllib.request
    d = json.loads(urllib.request.urlopen(
        urllib.request.Request(f"https://hf-mirror.com/api/datasets/{repo}", headers=UA),
        timeout=90).read())
    return [s["rfilename"] for s in d.get("siblings", [])]


def grab(repo: str, name: str, dst: pathlib.Path) -> pathlib.Path:
    url = f"https://hf-mirror.com/datasets/{repo}/resolve/main/{name}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(4):
        subprocess.run(["curl", "-sL", "-C", "-", "--retry", "3", "--max-time", "300",
                        "-o", str(dst), url], check=False)
        if dst.is_file() and dst.stat().st_size > 10_000:
            return dst
    return dst


def pick_text(obj) -> str | None:
    if isinstance(obj, str):
        return obj
    if not isinstance(obj, dict):
        return None
    for k in ("text", "content", "output", "answer", "instruction", "body", "question"):
        v = obj.get(k)
        if isinstance(v, str) and len(v) > 100:
            return v
    parts = [str(v) for v in obj.values() if isinstance(v, str) and len(v) > 60]
    return "\n".join(parts) if parts else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=50_000_000)
    ap.add_argument("--max-files", type=int, default=60)
    a = ap.parse_args()

    import numpy as np
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(TOK)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path("/tmp/incremental")
    files = [f for f in siblings(a.repo) if f.endswith((".jsonl", ".json", ".parquet"))]
    files.sort()
    print(f"{a.repo}: {len(files)} 个数据文件 · 目标 {a.max_tokens / 1e6:.0f}M token", flush=True)

    tokens = docs = 0
    fh = open(out / f"{a.profile}-000.bin", "wb")

    def emit(text: str) -> bool:
        nonlocal tokens, docs
        text = text.strip()
        if len(text) < 200 or UA_SKIP.search(text[:200]):
            return False
        ids = tk.encode(text).ids
        for i in range(0, len(ids), 4096):
            seg = ids[i:i + 4096]
            fh.write(np.asarray([1] + seg, dtype=np.uint16).tobytes())
            tokens += len(seg) + 1
        docs += 1
        return tokens >= a.max_tokens

    for name in files[: a.max_files]:
        if tokens >= a.max_tokens:
            break
        p = grab(a.repo, name, tmp / name.replace("/", "__"))
        if not p.is_file() or p.stat().st_size < 10_000:
            continue
        try:
            if p.suffix == ".parquet":
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(p)
                for batch in pf.iter_batches(batch_size=500):
                    obj = batch.to_pylist()
                    for row in obj:
                        t = pick_text(row)
                        if t and emit(t):
                            break
                    if tokens >= a.max_tokens:
                        break
            elif p.suffix == ".jsonl":
                with open(p, encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        try:
                            t = pick_text(json.loads(line))
                        except json.JSONDecodeError:
                            continue
                        if t and emit(t):
                            break
            else:  # 单个 json：可能是 list
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore")[:50_000_000])
                if isinstance(data, dict):
                    data = [data]
                for row in data:
                    t = pick_text(row)
                    if t and emit(t):
                        break
        except Exception as e:  # noqa: BLE001
            print(f"  跳过 {name}: {type(e).__name__}", flush=True)
        p.unlink(missing_ok=True)
        print(f"  {name} · 累计 {tokens / 1e6:.1f}M token", flush=True)

    fh.close()
    st = {"profile": a.profile, "repo": a.repo, "tokens": tokens, "docs": docs,
          "shards": [{"file": f"{a.profile}-000.bin", "tokens": tokens}]}
    (out / "state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成 {tokens:,} token · {docs:,} 篇 → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
