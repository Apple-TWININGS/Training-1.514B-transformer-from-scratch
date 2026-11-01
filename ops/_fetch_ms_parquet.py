# -*- coding: utf-8 -*-
"""从 **ModelScope** 抓 parquet 语料（低内存 + 断点续传）。

为什么换源：hf-mirror 对 `smollm-corpus` 限流（429），单流被压到几乎不动；
ModelScope 的镜像 `AI-ModelScope/smollm-corpus` 不限流，且数据机在国内。

内存约束：数据机 cgroup 只有 2 GB，所以**先 curl 落盘**（不是流式下到内存），
再用 `pyarrow.parquet.ParquetFile.iter_batches` 边读边写 jsonl.gz，读完立刻删分片。

用法：
    python ops/_fetch_ms_parquet.py --repo AI-ModelScope/smollm-corpus \
        --prefix cosmopedia-v2 --name cosmopedia --field text --max-gb 6
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request

RAW = pathlib.Path("/root/autodl-tmp/raw")
API = "https://modelscope.cn/api/v1/datasets/{repo}/repo/tree?Revision=master&Path={path}&PageSize=200"
FILE = "https://modelscope.cn/api/v1/datasets/{repo}/repo?Revision=master&FilePath={fp}"


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def list_files(repo: str, path: str) -> list[str]:
    url = API.format(repo=repo, path=urllib.parse.quote(path))
    with urllib.request.urlopen(url, timeout=60) as r:
        d = json.loads(r.read())
    out = []
    for f in (d.get("Data") or {}).get("Files") or []:
        if f.get("Type") == "blob" and f.get("Name", "").endswith(".parquet"):
            out.append(f"{path}/{f['Name']}")
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="text")
    ap.add_argument("--max-gb", type=float, default=6.0)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--files", type=int, default=200, help="最多处理多少分片")
    a = ap.parse_args()

    import pyarrow.parquet as pq

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{a.name}.jsonl.gz"
    files = list_files(a.repo, a.prefix)[: a.files]
    log(f"{a.repo}/{a.prefix}: {len(files)} 片，目标 {a.max_gb} GB，追加写 {out.name}")
    if not files:
        log("✗ 没列到分片（检查 repo / prefix）")
        return 1

    n_doc, written, t0 = 0, 0, time.time()
    with gzip.open(out, "at", encoding="utf-8", compresslevel=4) as f:
        for i, fp in enumerate(files, 1):
            url = FILE.format(repo=a.repo, fp=urllib.parse.quote(fp))
            with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False, dir="/tmp") as tmp:
                local = tmp.name
            rc = subprocess.run(["curl", "-sSL", "--max-time", "1800", "-o", local, url]).returncode
            if rc != 0:
                log(f"  ✗ 第 {i} 片下载失败 rc={rc}")
                os.unlink(local)
                continue
            try:
                pf = pq.ParquetFile(local)
                for batch in pf.iter_batches(batch_size=a.batch, columns=[a.field]):
                    for v in batch.column(0).to_pylist():
                        if not isinstance(v, str) or len(v) < 40:
                            continue
                        line = json.dumps({"text": v}, ensure_ascii=False)
                        f.write(line + "\n")
                        n_doc += 1
                        written += len(line)
            finally:
                os.unlink(local)
            el = max(1e-6, time.time() - t0)
            log(f"  {i}/{len(files)} · {n_doc} 篇 · {written/1e9:.3f} GB文本 · {written/1e6/el:.2f} MB/s")
            if written / 1e9 >= a.max_gb:
                log("达到目标体量，停止")
                break
    log(f"完成 {a.name}: {n_doc} 篇 · {written/1e9:.2f} GB 文本 · {out.stat().st_size/1e9:.2f} GB gz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
