# -*- coding: utf-8 -*-
"""FineWeb-Edu 10BT → 65k 词表 uint16 bins（2026-11-13）

输入：/root/autodl-tmp/raw/fineweb_edu_10BT/sample/10BT/*.parquet（14 个，28.5 GB，约 10B token）
输出：/root/autodl-tmp/corpus-v21/en_edu/*.bin（每片约 1B token，uint16）
规则：
  · 文档之间插 EOS（id=1），与其它桶一致
  · 多进程：每个 parquet 一个进程，encode_batch 批处理
  · **只有全部成功且总 token ≥ 9B 才删 parquet**（失败保留，便于重跑）
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import time
from multiprocessing import Process, Queue

import numpy as np

RAW = "/root/autodl-tmp/raw/fineweb_edu_10BT/sample/10BT"
OUT = "/root/autodl-tmp/corpus-v21/en_edu"
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
MAX_TOK = 1_000_000_000          #: 每片上限
BATCH = 1000


def worker(files: list[str], wid: int, out_path: str, q: Queue) -> None:
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq

    tok = Tokenizer.from_file(TOK)
    tok.no_padding()
    tok.no_truncation()
    n_tok = 0
    t0 = time.time()
    with open(out_path, "wb") as f:
        for path in files:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=BATCH, columns=["text"]):
                texts = [t for t in batch.column("text").to_pylist() if t]
                if not texts:
                    continue
                encs = tok.encode_batch(texts, add_special_tokens=False)
                for e in encs:
                    arr = np.asarray(e.ids, dtype=np.uint16)
                    f.write(arr.tobytes())
                    f.write(np.asarray([EOS], dtype=np.uint16).tobytes())
                    n_tok += len(arr) + 1
            print(f"[w{wid}] {os.path.basename(path)} 完成 · 累计 {n_tok/1e9:.2f}B · "
                  f"{n_tok/max(1, time.time()-t0)/1e6:.1f}M tok/s", flush=True)
    q.put((wid, out_path, n_tok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--keep-raw", action="store_true")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(RAW, "*.parquet")))
    print(f"parquet {len(files)} 个 · {sum(os.path.getsize(f) for f in files)/1e9:.1f} GB")
    if not files:
        raise SystemExit("没有 parquet，先下载")
    if not a.apply:
        print("（dry-run）")
        return

    os.makedirs(OUT, exist_ok=True)
    #: 按文件大小均衡分配
    buckets: list[list[str]] = [[] for _ in range(a.workers)]
    for i, f in enumerate(files):
        buckets[i % a.workers].append(f)
    buckets = [b for b in buckets if b]

    q: Queue = Queue()
    procs = []
    for wid, fl in enumerate(buckets):
        out_path = os.path.join(OUT, f"en_edu_{wid:02d}.bin")
        p = Process(target=worker, args=(fl, wid, out_path, q))
        p.start()
        procs.append(p)

    results = [q.get() for _ in range(len(procs))]
    for p in procs:
        p.join()

    total = sum(r[2] for r in results)
    print(f"\n合计 {total/1e9:.2f}B token · 文件 {len(results)} 个")
    for wid, path, n in sorted(results):
        sz = os.path.getsize(path)
        print(f"  {os.path.basename(path):<18}{sz/2/1e9:.2f}B token · {sz/2**30:.2f} GiB")

    meta = {
        "bucket": "en_edu",
        "profile": "en_edu",
        "source": "HuggingFaceFW/fineweb-edu sample/10BT",
        "files": [os.path.basename(r[1]) for r in results],
        "tokens": total,
        "eos_between_docs": True,
        "tokenizer": "tokenizer65k",
        "built_at": time.strftime("%F %T"),
    }
    json.dump(meta, io.open(os.path.join(OUT, "_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    if total >= 9_000_000_000:
        if a.keep_raw:
            print("保留 parquet（--keep-raw）")
        else:
            freed = 0
            for f in files:
                try:
                    freed += os.path.getsize(f)
                    os.remove(f)
                except OSError:
                    pass
            print(f"已删 parquet，释放 {freed/1e9:.1f} GB")
    else:
        print(f"⚠️ 总 token {total/1e9:.2f}B < 9B，保留 parquet 以便重跑")


if __name__ == "__main__":
    main()
