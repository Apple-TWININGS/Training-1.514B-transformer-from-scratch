"""在本机并行分词 gutenberg parquet（4 路），再合并成 400M token 一片的 bins。

为什么要在本机做
----------------
002 的 cgroup 只有 2 GiB（v1：`memory.limit_in_bytes = 2147483648`），
而这个数据集单个 row group 的 TEXT 列解压后 467MB，pyarrow 一读就 SIGKILL。
本机 16GB 内存，单文件单进程实测 11.0 分钟 / 1,302 本 / 178,803,318 token，
所以用「每进程一个 parquet 子目录（硬链接，不占盘）」的方式开 4 路。

为什么不用 `--skip/--files` 切任务
----------------------------------
`_gut_hf.py` 的输出名固定是 `gutenberg_en-000.bin`，多个进程写同一个目录会互相覆盖。
所以每个 worker 有独立的硬链接目录 + 独立的输出目录，最后在这里按顺序拼接、
按 400M token 重新分片。

用法
----
    python ops/corpus/_gut_par_local.py                 # 4 路，处理 D:\_gut_parquet 里全部
    python ops/corpus/_gut_par_local.py --workers 3
    python ops/corpus/_gut_par_local.py --merge-only    # 只合并 w*/ 下已有结果
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
PY = sys.executable
GUT = REPO / "ops" / "corpus" / "_gut_hf.py"
TOK = REPO / "checkpoints" / "_sft250m" / "n336" / "tokenizer65k" / "tokenizer.json"
SHARD = 400_000_000


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def link_dir(src_files: list[pathlib.Path], dst: pathlib.Path) -> None:
    """建一个只放硬链接的目录（同一卷内不占额外空间）。"""
    dst.mkdir(parents=True, exist_ok=True)
    for p in src_files:
        d = dst / p.name
        if d.exists():
            continue
        try:
            os.link(p, d)
        except OSError:                      # 跨卷等：退化成复制
            shutil.copy2(p, d)


def merge(work: pathlib.Path, out: pathlib.Path, workers: int) -> dict:
    """按 w0..wN 顺序拼接，重新按 SHARD 切。"""
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("gutenberg_en-*.bin"):
        old.unlink()
    st = {"workers": {}, "tokens": 0, "shard": 0, "shard_tokens": 0}
    fh = None
    try:
        for k in range(workers):
            wdir = work / f"w{k}"
            bins = sorted((wdir / "gutenberg_en_bins").glob("gutenberg_en-*.bin"))
            meta = wdir / "gutenberg_en_bins" / "gutenberg_en_state.json"
            if meta.is_file():
                m = json.loads(meta.read_text(encoding="utf-8"))
                st["workers"][f"w{k}"] = {x: m.get(x) for x in ("docs", "chars", "tokens")}
            for b in bins:
                arr = np.fromfile(b, dtype=np.uint16)
                i = 0
                while i < arr.size:
                    if fh is None:
                        fh = open(out / f"gutenberg_en-{st['shard']:03d}.bin", "ab")
                    room = SHARD - st["shard_tokens"]
                    take = min(room, arr.size - i)
                    fh.write(arr[i:i + take].tobytes())
                    st["shard_tokens"] += int(take)
                    st["tokens"] += int(take)
                    i += take
                    if st["shard_tokens"] >= SHARD:
                        fh.close()
                        fh = None
                        st["shard"] += 1
                        st["shard_tokens"] = 0
    finally:
        if fh is not None:
            fh.close()
    st["bins"] = sorted(p.name for p in out.glob("gutenberg_en-*.bin"))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=r"D:\_gut_parquet")
    ap.add_argument("--split", default=r"D:\_gut_split")
    ap.add_argument("--bins", default=r"D:\_gut_bins")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    work, split, bins = pathlib.Path(a.work), pathlib.Path(a.split), pathlib.Path(a.bins)

    if not a.merge_only:
        files = sorted(work.glob("*.parquet"))
        if not files:
            raise SystemExit(f"{work} 里没有 parquet")
        say(f"{len(files)} 个 parquet · {a.workers} 路")
        groups = [files[i::a.workers] for i in range(a.workers)]
        procs = []
        for k, g in enumerate(groups):
            if not g:
                continue
            wdir = split / f"w{k}"
            link_dir(g, wdir)
            (wdir / "gutenberg_en_bins").mkdir(parents=True, exist_ok=True)
            log = open(split / f"w{k}.log", "w", encoding="utf-8")
            cmd = [PY, "-u", str(GUT), "--work", str(wdir), "--out", str(wdir / "gutenberg_en_bins"),
                   "--tok", str(TOK), "--no-download"]
            say(f"  w{k}: {len(g)} 个文件 → {wdir}")
            procs.append((k, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
        for k, p, log in procs:
            rc = p.wait()
            log.close()
            say(f"  w{k} 结束 rc={rc}")
        say("全部 worker 结束")

    st = merge(split, bins, a.workers)
    (bins / "gutenberg_en_state.json").write_text(
        json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"合并完成：{st['tokens']:,} token / {len(st['bins'])} 片 / "
        f"{sum(w.get('docs') or 0 for w in st['workers'].values()):,} 本")
    total = sum((bins / b).stat().st_size for b in st["bins"])
    say(f"bin 合计 {total/1e9:.2f} GB")


if __name__ == "__main__":
    main()
