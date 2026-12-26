"""在 002 上把中文维基全库 parquet 拉下来（1.72 GB，6 个文件）。

002 限制：0.5 核 / 2 GiB 内存 → 只做下载与逐文件流式读取，不做大内存操作。
落盘：<HOME>/zhwiki/
"""
from __future__ import annotations

import os
import pathlib
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
REPO = "wikimedia/wikipedia"
CONFIG = "20231101.zh"
OUT = pathlib.Path("<HOME>/zhwiki")


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import HfApi, hf_hub_download

    tk = None
    p = "<HOME>/.cache/huggingface/token"
    if os.path.exists(p):
        tk = open(p).read().strip()

    api = HfApi(endpoint=os.environ["HF_ENDPOINT"], token=tk)
    files = api.list_repo_files(REPO, repo_type="dataset")
    pq = [f for f in files if f.startswith(CONFIG + "/") and f.endswith(".parquet")]
    pq.sort()
    say(f"{CONFIG}: {len(pq)} 个 parquet")
    total = 0
    for i, f in enumerate(pq, 1):
        t0 = time.time()
        path = hf_hub_download(REPO, f, repo_type="dataset", token=tk,
                               local_dir=str(OUT))
        sz = os.path.getsize(path)
        total += sz
        say(f"  [{i}/{len(pq)}] {f.split('/')[-1]:24s} {sz/1e6:7.1f} MB "
            f"{time.time()-t0:5.0f}s · 累计 {total/1e9:.2f} GB")
    say(f"完成，共 {total/1e9:.2f} GB → {OUT}")
    #: 列出列名（读第一个文件的 schema，不加载数据）
    import pyarrow.parquet as pq_
    pf = pq_.ParquetFile(sorted(OUT.rglob("*.parquet"))[0])
    say(f"schema: {pf.schema_arrow.names} · 行数 {pf.metadata.num_rows:,} · "
        f"行组 {pf.metadata.num_row_groups}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
