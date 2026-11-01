# -*- coding: utf-8 -*-
"""分片级断点续传：**一片一个文件，片内原子**。

为什么重写：老脚本把 104 片追加进**同一个 gz**，中途 DNS 挂掉再 `--skip` 重启，
会导致"半片"被重复写一遍（语料重复 = 训练集污染）。这里改成：

    raw/<name>/part-00003.jsonl.gz          ← 完成的分片（写完才改名，原子）
    raw/<name>/part-00003.jsonl.gz.tmp      ← 正在写的（挂了就是垃圾，重启时删掉）

于是"哪片做完了"= 文件是否存在，不需要额外的状态文件；重复跑不会写重。

用法：
    python ops/fetch_shard.py --repo HuggingFaceTB/smollm-corpus --prefix cosmopedia-v2 \
        --name cosmopedia --field text --max-gb 4 --shard 3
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
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def list_shards(repo: str, prefix: str) -> list[str]:
    from huggingface_hub import list_repo_files
    return sorted(f for f in list_repo_files(repo, repo_type="dataset")
                  if f.startswith(prefix) and f.endswith(".parquet"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="text")
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--shard", type=int, required=True, help="0 起始的分片号")
    ap.add_argument("--list", action="store_true", help="只列出分片数")
    a = ap.parse_args()

    files = list_shards(a.repo, a.prefix)
    if a.list:
        log(f"{a.repo}/{a.prefix}: {len(files)} 片")
        return 0
    if not (0 <= a.shard < len(files)):
        log(f"分片号越界：{a.shard} / 共 {len(files)}")
        return 2

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    outdir = RAW / a.name
    outdir.mkdir(parents=True, exist_ok=True)
    final = outdir / f"part-{a.shard:05d}.jsonl.gz"
    tmp = outdir / f"part-{a.shard:05d}.jsonl.gz.tmp"
    if final.is_file():
        log(f"第 {a.shard} 片已完成（{final.stat().st_size/1e6:.1f} MB），跳过")
        return 0
    tmp.unlink(missing_ok=True)

    fs = HfFileSystem()
    rel = files[a.shard]
    n_doc, written, t0 = 0, 0, time.time()
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as f:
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
    tmp.replace(final)
    el = max(1e-6, time.time() - t0)
    log(f"第 {a.shard} 片完成：{n_doc} 篇 · {written/1e9:.3f} GB 文本 · "
        f"{written/1e6/el:.2f} MB/s · gz {final.stat().st_size/1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
