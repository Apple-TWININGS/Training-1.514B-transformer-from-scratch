"""从 HF 的 `sedthh/gutenberg_english` 取英文公版书全文，分词后落 bins。

为什么放弃抓 gutenberg.org
--------------------------
直接抓站跑到 2,400 本后开始大面积失败（失败数从 5 涨到 34,238），
对方开始限流/封锁。HF 上有三个镜像数据集，走 002 的内网镜像更快更稳：
  · sedthh/gutenberg_english     10.75 GB（选用）
  · manu/project_gutenberg       14.40 GB
  · common-pile/project_gutenberg 10.00 GB

产物
----
/root/guten_bins/gutenberg_en/*.bin + state.json
"""
from __future__ import annotations

import json
import os
import pathlib
import time
from array import array

import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
REPO = "sedthh/gutenberg_english"
#: 2026-10-30：002 系统盘（overlay 30G）满了，原始 parquet 已挪到数据盘，
#: 所以默认路径跟着改；要复现旧行为可以传 --work / --out。
WORK = pathlib.Path("/root/autodl-tmp/raw/gutenberg_hf")
OUT = pathlib.Path("/root/guten_bins/gutenberg_en")
FLUSH = 4_000_000
SHARD = 400_000_000


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    global WORK, OUT
    import argparse
    ap = argparse.ArgumentParser(description="HF gutenberg_english → 65k 分词 bins")
    ap.add_argument("--work", default=str(WORK), help="parquet 所在目录（支持已有文件，不再下载）")
    ap.add_argument("--out", default=str(OUT), help="bins 输出目录")
    ap.add_argument("--tok", default="/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ap.add_argument("--no-download", action="store_true", help="只用目录里已有的 parquet")
    ap.add_argument("--files", type=int, default=0, help="只处理前 N 个 parquet（0=全部）")
    ap.add_argument("--skip", type=int, default=0, help="跳过前 N 个 parquet（断点续跑）")
    a = ap.parse_args()
    WORK = pathlib.Path(a.work)
    OUT = pathlib.Path(a.out)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import HfApi, hf_hub_download

    if a.no_download and any(WORK.rglob("*.parquet")):
        say("跳过下载（--no-download，已有 parquet）")
        pq = []
    else:
        files = api.list_repo_files(REPO, repo_type="dataset")
        pq = sorted(f for f in files if f.endswith(".parquet"))
        say(f"{len(pq)} 个 parquet")
        total = 0
        for i, f in enumerate(pq, 1):
            t0 = time.time()
            p = hf_hub_download(REPO, f, repo_type="dataset", local_dir=str(WORK))
            sz = os.path.getsize(p)
            total += sz
            if i % 5 == 0 or i == len(pq):
                say(f"  [{i}/{len(pq)}] {sz/1e6:7.1f} MB {time.time()-t0:4.0f}s · "
                    f"累计 {total/1e9:.2f} GB")
        say(f"下载完成 {total/1e9:.2f} GB")

    #: 先看 schema
    import pyarrow.parquet as pq_
    pf = pq_.ParquetFile(sorted(WORK.rglob("*.parquet"))[0])
    say(f"schema: {pf.schema_arrow.names} · 行数 {pf.metadata.num_rows:,}")

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tok)
    eos = tk.token_to_id("</s>") or 1

    st = {"rows": 0, "docs": 0, "chars": 0, "tokens": 0, "shard": 0, "shard_tokens": 0}
    buf = {"a": array("H"), "fh": None}

    def flush(force=False):
        if len(buf["a"]) < FLUSH and not force:
            return
        if not buf["a"]:
            return
        if buf["fh"] is None:
            buf["fh"] = open(OUT / f"gutenberg_en-{st['shard']:03d}.bin", "ab")
        buf["fh"].write(np.frombuffer(buf["a"], dtype=np.uint16).tobytes())
        st["tokens"] += len(buf["a"])
        st["shard_tokens"] += len(buf["a"])
        buf["a"] = array("H")
        if st["shard_tokens"] >= SHARD:
            buf["fh"].close()
            buf["fh"] = None
            st["shard"] += 1
            st["shard_tokens"] = 0

    t0 = time.time()
    import pyarrow as pa
    paths = sorted(WORK.rglob("*.parquet"))[a.skip:]
    if a.files:
        paths = paths[:a.files]
    say(f"要处理 {len(paths)} 个 parquet")
    #: 先把源文件的页缓存丢掉：002 的 2GiB 限额**把 page cache 也算进去**，
    #: 上一轮读过 11GB parquet 之后，容器额度往往已经被缓存占满，
    #: 新进程一分配内存就被 Killed（实测就是这么死的）。
    for _p in paths:
        try:
            _fh = os.open(_p, os.O_RDONLY)
            os.posix_fadvise(_fh, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(_fh)
        except (AttributeError, OSError):
            break
    say("已请求丢弃源文件页缓存")

    def release(fh):
        """把箭头内存池和页缓存放掉。

        002 的容器只有 2GiB，而 `sedthh/gutenberg_english` 一个 row group 的 TEXT
        列解压后就 467MB（实测 8 行就把 RSS 顶到 1214MB）。不主动归还的话，
        读完两三个文件就会被 Killed —— 日志只停在上一行，连 traceback 都没有。
        """
        pa.default_memory_pool().release_unused()
        try:
            os.posix_fadvise(fh, 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass

    for path in paths:
        pf = pq_.ParquetFile(path)
        cols = [c for c in ("text", "content", "body", "TEXT") if c in pf.schema_arrow.names]
        if not cols:
            say(f"⚠️ {path.name} 没有正文列（{pf.schema_arrow.names}）")
            continue
        col = cols[0]
        #: 【为什么按 row group 读】pyarrow 的 `iter_batches` 默认 `pre_buffer=True`，
        #: 会把**整个列块**一次性缓冲进内存池：这一本语料每个文件两个 row group，
        #: 解压后 467MB + 116MB。002 的容器只有 2GiB，且**把 page cache 也算进去**，
        #: 于是进程刚读完 schema 就被 Killed（日志停在那行，连 traceback 都没有）。
        #: 而 `ParquetFile.iter_batches` 在我们的 pyarrow 版本里**不接受**
        #: `pre_buffer` 参数（会 TypeError），`ds.Scanner` 也不接受。
        #: 所以改成显式按 row group `read_row_group`：一个 row group 最多 467MB，
        #: 读完立刻 del + release_unused，峰值压在 ~600MB。
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[col])
            n = tbl.num_rows
            try:
                for i in range(0, n, 4):
                    for text in tbl.slice(i, 4).column(0).to_pylist():
                        st["rows"] += 1
                        if not text or len(text) < 1000:
                            continue
                        st["chars"] += len(text)
                        buf["a"].append(eos)
                        buf["a"].extend(tk.encode(text).ids)
                        st["docs"] += 1
                        flush()
                        #: 一个 parquet 1,305 本书、每本约 0.3s 分词 → 单文件要几分钟，
                        #: 外面只看得到「要处理 N 个」，会以为卡死。每 200 本报一次进度。
                        if st["docs"] % 200 == 0:
                            say(f"    … {st['docs']:,} 本 · {st['tokens']/1e6:.0f}M token")
            finally:
                del tbl
                pa.default_memory_pool().release_unused()
        pf = None
        fh = os.open(path, os.O_RDONLY)
        release(fh)
        os.close(fh)
        say(f"  {path.name} · {st['docs']:,} 本 · {st['tokens']/1e6:.0f}M token")

    flush(force=True)
    if buf["fh"]:
        buf["fh"].close()
    (OUT / "gutenberg_en_state.json").write_text(json.dumps(st, ensure_ascii=False, indent=1),
                                                 encoding="utf-8")
    say(f"完成：{st['docs']:,} 本 · {st['chars']:,} 字符 → {st['tokens']:,} token "
        f"· {(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
