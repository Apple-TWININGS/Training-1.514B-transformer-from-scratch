# -*- coding: utf-8 -*-
"""直连 parquet 下载器：绕过 `datasets` 流式（它在我们这台机上反复死掉），改用镜像 API + 逐片下载。

为什么不用 `datasets(streaming=True)`：
  ① `datasets>=5` 不再支持脚本式数据集（`github-code` / `apps` 全废）；
  ② 流式在 `hf-mirror` 上会中途断（我们 10 分钟里死了两次，日志连异常都没留）；
  ③ 我们要的是"取够 N 片就停"，直连更可控、可断点续、可并行。

做法：
  1. `GET {endpoint}/api/datasets/{repo}/tree/main/{prefix}` 拿到文件清单（含大小）；
  2. 逐片 `curl -C -` 下载到本地（断点续传），下完立刻用 pyarrow 转成 `{"text": ...}` 的 jsonl.gz；
  3. 转完删掉 parquet（省盘），累计字符数够目标就停。

用法：
  python ops/_fetch_parquet.py --repo HuggingFaceTB/smollm-corpus --prefix fineweb-edu-dedup \
      --out /root/autodl-tmp/raw/en.jsonl.gz --shards 6 --field text
  python ops/_fetch_parquet.py --repo open-web-math/open-web-math --prefix data \
      --out /root/autodl-tmp/raw/math.jsonl.gz --shards 8 --field text
"""
from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import subprocess
import sys
import time

ENDPOINT = "https://hf-mirror.com"


def list_files(repo: str, prefix: str) -> list[dict]:
    url = f"{ENDPOINT}/api/datasets/{repo}/tree/main/{prefix}"
    out = subprocess.run(["curl", "-s", "--max-time", "60", url], capture_output=True, text=True)
    try:
        items = json.loads(out.stdout)
    except json.JSONDecodeError:
        raise SystemExit(f"✗ 列不出文件：{url} → {out.stdout[:200]}")
    files = [it for it in items if it.get("type") == "file" and it["path"].endswith(".parquet")]
    files.sort(key=lambda x: x["path"])
    return files


def download(repo: str, path: str, dst: pathlib.Path) -> bool:
    """下载一片 parquet。

    ⚠️ `curl -C -`（断点续传）在**文件不存在**时会直接报错返回、什么也不写 ——
    第一版就是这么把所有片都下成 0 字节、转换出 0 字符的。所以只在"已有部分文件"时才带 `-C -`。
    """
    url = f"{ENDPOINT}/datasets/{repo}/resolve/main/{path}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    args = ["curl", "-sL", "--retry", "3", "--max-time", "3600", "-o", str(dst), url]
    if dst.is_file() and dst.stat().st_size > 1_000_000:
        args.insert(2, "-C")
        args.insert(3, "-")
    r = subprocess.run(args)
    return r.returncode == 0 and dst.is_file() and dst.stat().st_size > 1e6


def convert(parquet: pathlib.Path, out_gz: pathlib.Path, field: str) -> int:
    """只读**需要的列**，并且分批小一点。

    ⚠️ 第一版 `iter_batches(batch_size=512)` 不带 `columns=`，会把 `metadata` / `url` 这些
    大列一起读进来 —— 2.4 GB 的 parquet 展开后把容器内存打爆，进程被内核**静默 OOM kill**
    （日志里连异常都没有，看起来就像"什么都没发生"）。只读 `field` 列后内存降到百分之一。
    """
    import pyarrow.parquet as pq
    got = 0
    pf = pq.ParquetFile(parquet)
    names = pf.schema_arrow.names
    cols_want = [c for c in (field, "content", "code", "problem") if c in names]
    if not cols_want:
        print(f"  ⚠️ {parquet.name} 里没有 {field} 或候选列，跳过（列：{names[:8]}）")
        return 0
    with gzip.open(out_gz, "at", encoding="utf-8") as f:
        for batch in pf.iter_batches(batch_size=256, columns=cols_want):
            cols = batch.to_pydict()
            for i in range(batch.num_rows):
                text = ""
                for c in cols_want:
                    v = cols.get(c)
                    if isinstance(v, list) and i < len(v) and isinstance(v[i], str):
                        text = v[i]
                        if text:
                            break
                if not isinstance(text, str) or len(text) < 200:
                    continue
                f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                got += len(text)
    return got


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--field", default="text")
    ap.add_argument("--chars-goal", type=float, default=0.0, help="够了就停（单位 B 字符）")
    a = ap.parse_args()

    out_gz = pathlib.Path(a.out)
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    cache = pathlib.Path("/root/autodl-tmp/_pq")
    cache.mkdir(parents=True, exist_ok=True)

    files = list_files(a.repo, a.prefix)
    print(f"{a.repo}/{a.prefix}: {len(files)} 片，取前 {a.shards} 片（每片约 "
          f"{files[0]['size']/1e9:.2f} GB）" if files else "✗ 没有文件")
    total_chars, t0 = 0, time.time()
    for i, meta in enumerate(files[: a.shards], 1):
        name = pathlib.Path(meta["path"]).name
        pq = cache / name
        t1 = time.time()
        ok = download(a.repo, meta["path"], pq)
        if not ok:
            print(f"  ✗ {name} 下载失败（继续下一片）")
            continue
        chars = convert(pq, out_gz, a.field)
        total_chars += chars
        pq.unlink(missing_ok=True)
        el = time.time() - t1
        print(f"  [{i}/{a.shards}] {name} → +{chars/1e9:.2f}B 字符 · 用时 {el/60:.1f} 分钟 "
              f"· 累计 {total_chars/1e9:.2f}B", flush=True)
        if a.chars_goal and total_chars >= a.chars_goal * 1e9:
            print("  达到目标字符数，停")
            break
    print(f"完成：{total_chars/1e9:.2f}B 字符 → {out_gz}（{(time.time()-t0)/60:.0f} 分钟）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
