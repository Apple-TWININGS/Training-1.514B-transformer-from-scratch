# -*- coding: utf-8 -*-
"""按 parquet 分片抓语料（**低内存**版）：数据机 cgroup 只有 2 GB，`datasets` 的 streaming
会在拉 parquet 时被 OOM kill（实际发生过：cosmopedia 一启动就 Killed）。

做法：逐个 parquet 下载 → `ParquetFile.iter_batches` 流式读 → 追加写 jsonl.gz → 删 parquet。
峰值内存只跟 batch（默认 1000 行）有关，不跟分片大小有关。

用法（数据机上）：
    python ops/_fetch_parquet_text.py --repo HuggingFaceTB/smollm-corpus --prefix cosmopedia-v2 \
        --name cosmopedia --field text --max-gb 6
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import time

RAW = pathlib.Path("/root/autodl-tmp/raw")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="text")
    ap.add_argument("--max-gb", type=float, default=6.0, help="写到这么多 GB 就停（默认 6）")
    ap.add_argument("--batch", type=int, default=1000)
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{a.name}.jsonl.gz"
    if out.is_file() and out.stat().st_size > 10_000_000:
        log(f"{a.name} 已存在 {out.stat().st_size/1e9:.2f} GB，跳过")
        return 0

    files = [f for f in list_repo_files(a.repo, repo_type="dataset")
             if f.startswith(a.prefix) and f.endswith(".parquet")]
    files.sort()
    log(f"{a.repo}/{a.prefix}: {len(files)} 个 parquet 分片，目标 {a.max_gb} GB")

    n_doc = 0
    written = 0
    t0 = time.time()
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=4) as f:
        for i, rel in enumerate(files, 1):
            local = hf_hub_download(a.repo, rel, repo_type="dataset")
            pf = pq.ParquetFile(local)
            for batch in pf.iter_batches(batch_size=a.batch, columns=[a.field]):
                for v in batch.column(0).to_pylist():
                    if not isinstance(v, str) or len(v) < 40:
                        continue
                    line = json.dumps({"text": v}, ensure_ascii=False)
                    f.write(line + "\n")
                    n_doc += 1
                    written += len(line)
            os.unlink(local)                       #: 立刻删分片，别把磁盘吃满
            el = max(1e-6, time.time() - t0)
            log(f"  {i}/{len(files)} 片 · {n_doc} 篇 · {written/1e9:.3f} GB文本 · "
                f"{written/1e6/el:.2f} MB/s")
            if written / 1e9 >= a.max_gb:
                log("达到目标体量，停止")
                break
    log(f"完成 {a.name}: {n_doc} 篇 · {written/1e9:.2f} GB 文本 · {out.stat().st_size/1e9:.2f} GB gz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
