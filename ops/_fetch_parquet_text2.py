# -*- coding: utf-8 -*-
"""低内存 parquet 抓取（v2）：**用 HfFileSystem 的 range 读**，不把分片下到本地。

教训：这台数据机的 cgroup 只有 **2 GB**（`/sys/fs/cgroup/memory.max = 2147483648`），
`hf_hub_download` 一个 1 GB 的分片 + page cache 就足够把进程 OOM kill（cosmopedia 连掛两次）。
改成 `fsspec`/`HfFileSystem` 流式 range 读 + `iter_batches`，峰值只跟 batch 有关。

用法：
    python ops/_fetch_parquet_text2.py --repo HuggingFaceTB/smollm-corpus --prefix cosmopedia-v2 \
        --name cosmopedia --field text --max-gb 6
    python ops/_fetch_parquet_text2.py --repo HuggingFaceFW/fineweb --prefix sample-10BT \
        --name fineweb_sample --field text --max-gb 3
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
    ap.add_argument("--max-gb", type=float, default=6.0)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--skip", type=int, default=0, help="跳过分片数（断点续跑）")
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem, list_repo_files

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{a.name}.jsonl.gz"
    fs = HfFileSystem()
    files = sorted(f for f in list_repo_files(a.repo, repo_type="dataset")
                   if f.startswith(a.prefix) and f.endswith(".parquet"))
    log(f"{a.repo}/{a.prefix}: {len(files)} 片，从第 {a.skip+1} 片开始，目标 {a.max_gb} GB")

    n_doc, written, t0 = 0, 0, time.time()
    with gzip.open(out, "at", encoding="utf-8", compresslevel=4) as f:
        for i, rel in enumerate(files, 1):
            if i <= a.skip:
                continue
            try:
                with fs.open(f"datasets/{a.repo}/{rel}", "rb", block_size=1 << 20) as fh:
                    pf = pq.ParquetFile(fh)
                    for batch in pf.iter_batches(batch_size=a.batch, columns=[a.field]):
                        for v in batch.column(0).to_pylist():
                            if not isinstance(v, str) or len(v) < 40:
                                continue
                            line = json.dumps({"text": v}, ensure_ascii=False)
                            f.write(line + "\n")
                            n_doc += 1
                            written += len(line)
            except Exception as exc:                    # noqa: BLE001
                log(f"  ✗ 第 {i} 片失败：{type(exc).__name__}: {str(exc)[:90]}")
                continue
            el = max(1e-6, time.time() - t0)
            log(f"  {i}/{len(files)} · {n_doc} 篇 · {written/1e9:.3f} GB文本 · {written/1e6/el:.2f} MB/s")
            if written / 1e9 >= a.max_gb:
                log("达到目标体量，停止")
                break
    log(f"完成 {a.name}: {n_doc} 篇 · {written/1e9:.2f} GB 文本 · {out.stat().st_size/1e9:.2f} GB gz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
