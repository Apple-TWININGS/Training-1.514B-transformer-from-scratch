"""把 002 上的 gutenberg parquet 拉到本机（本机内存够，002 只有 2GiB）。

为什么不在 002 上直接分词
-------------------------
`sedthh/gutenberg_english` 每个文件两个 row group，TEXT 列解压后 467MB + 116MB。
002 的 cgroup 是 `memory.limit_in_bytes = 2147483648`（2 GiB，v1），
而容器里 jupyter/tensorboard/autopanel 已占 ~300MB。
实测：`ParquetFile.iter_batches` 默认 `pre_buffer=True` 会把整个列块缓冲进内存池，
`read_row_group` 也一样，进程在读完 schema 后立刻被 SIGKILL（bash 只打一个 Killed），
连 traceback 都没有。`pre_buffer` 参数在我们这个 pyarrow 版本的
`ParquetFile.iter_batches` / `Dataset.scanner` 里都不接受（TypeError）。

本机 16GB 内存 + 16 核，拉过来分词最简单。002 → 本机实测 3.0 MB/s，
11 GB 约 1 小时；分词本身几分钟。

用法
----
    python ops/corpus/_gut_pull_local.py            # 拉全部
    python ops/corpus/_gut_pull_local.py --files 3  # 只拉 3 个（试跑）
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
SSH = REPO / "ops" / "corpus" / "ssh_run.py"
ENV = r"D:\my_projects\_dsh_gpu\gpu.env.b1b"
REMOTE = "/root/autodl-tmp/raw/gutenberg_hf/data"


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\_gut_parquet")
    ap.add_argument("--files", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    #: `ssh_run.py` 没有 `-c` 这个开关：认不出来的参数会被拼成一条远程命令发给
    #: bash（`-c` 就变成 bash 自己的选项，打出 `bash [GNU long option] ...` 然后 exit 2）。
    #: 所以列表这一步也走 `-f <脚本文件>`。
    ls_script = out / "_ls.sh"
    ls_script.write_text(f"ls -1 {REMOTE}/*.parquet\n", encoding="utf-8")
    r = subprocess.run([sys.executable, str(SSH), "--env", ENV, "-f", str(ls_script)],
                       capture_output=True, text=True, encoding="utf-8")
    names = [x.strip().split("/")[-1] for x in r.stdout.splitlines() if x.strip().endswith(".parquet")]
    if not names:
        raise SystemExit(f"列不出远端文件：{r.stdout[-400:]} {r.stderr[-400:]}")
    names.sort()
    if a.files:
        names = names[: a.files]
    say(f"远端 {len(names)} 个 parquet")

    for i, name in enumerate(names, 1):
        dst = out / name
        if dst.exists() and dst.stat().st_size > 1 << 20:
            say(f"  [{i}/{len(names)}] 已有 {name}（{dst.stat().st_size/1e6:.0f} MB）跳过")
            continue
        t0 = time.time()
        subprocess.run([sys.executable, str(SSH), "--env", ENV, "get",
                        f"{REMOTE}/{name}", str(dst)], check=True)
        mb = dst.stat().st_size / 1e6
        say(f"  [{i}/{len(names)}] {name} {mb:.0f} MB {time.time()-t0:.0f}s "
            f"({mb/max(1e-9, time.time()-t0):.1f} MB/s)")
    say("完成")


if __name__ == "__main__":
    main()
