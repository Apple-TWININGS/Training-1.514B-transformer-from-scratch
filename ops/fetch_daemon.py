# -*- coding: utf-8 -*-
"""抓取守护进程：**断点续传 + 失败自动重启 + 进度落盘**。

它只做一件事：把分片一片一片交给 `ops/fetch_shard.py`（片内原子），
哪片挂了就等一会儿重试，重试超过阈值就换下一片，全抓完（或到目标体量）才退出。

为什么需要它：数据机的 DNS 会**间歇性**解析失败（`Errno -3`），
之前一个前台脚本挂两次、每次都要人工重启，还留下半片重复。

用法（数据机上，nohup 起）：
    nohup python -u ops/fetch_daemon.py \
        --repo HuggingFaceTB/smollm-corpus --prefix cosmopedia-v2 \
        --name cosmopedia --field text --max-gb 4 --workdir /root/autodl-tmp/rf \
        > /root/autodl-tmp/_tok_logs/daemon_cosmopedia.log 2>&1 &

进度可以随时看：
    python ops/fetch_daemon.py --name cosmopedia --status
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

RAW = pathlib.Path("/root/autodl-tmp/raw")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
STOP = False


def log(m: str) -> None:
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def on_term(*_a) -> None:
    global STOP
    STOP = True
    log("收到终止信号：当前分片跑完后退出")


def human_gb(n: float) -> str:
    return f"{n/1e9:.2f} GB"


def shard_files(name: str) -> list[pathlib.Path]:
    d = RAW / name
    if not d.is_dir():
        return []
    return sorted(d.glob("part-*.jsonl.gz"))


def status(name: str, repo: str, prefix: str, workdir: pathlib.Path) -> int:
    files = shard_files(name)
    total_docs = total_bytes = 0
    for f in files:
        total_bytes += f.stat().st_size
    #: 用 `--list` 拿总片数（不下载）
    p = subprocess.run([sys.executable, "ops/fetch_shard.py", "--repo", repo,
                        "--prefix", prefix, "--name", name, "--shard", "0", "--list"],
                       cwd=str(workdir), capture_output=True, text=True)
    total = None
    for line in (p.stdout or "").splitlines():
        if "片" in line:
            try:
                total = int(line.split(":")[1].split("片")[0].strip())
            except Exception:                        # noqa: BLE001
                pass
    log(f"{name}: 已完成 {len(files)}" + (f"/{total}" if total else "") +
        f" 片 · gz 合计 {human_gb(total_bytes)}")
    for f in files[-3:]:
        log(f"   最近：{f.name} · {f.stat().st_size/1e6:.1f} MB")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="text")
    ap.add_argument("--max-gb", type=float, default=4.0, help="文本 GB 上限（按已落盘 gz 估）")
    ap.add_argument("--max-attempts", type=int, default=6, help="单分片最多重试几次")
    ap.add_argument("--sleep", type=float, default=20.0, help="失败后的基础退避秒数")
    ap.add_argument("--workdir", default="/root/autodl-tmp/rf")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    workdir = pathlib.Path(a.workdir)

    if a.status:
        return status(a.name, a.repo, a.prefix, workdir)

    p = subprocess.run([sys.executable, "ops/fetch_shard.py", "--repo", a.repo,
                        "--prefix", a.prefix, "--name", a.name, "--shard", "0", "--list"],
                       cwd=str(workdir), capture_output=True, text=True)
    total = 0
    for line in (p.stdout or "").splitlines():
        if "片" in line:
            try:
                total = int(line.split(":")[1].split("片")[0].strip())
            except Exception:                        # noqa: BLE001
                pass
    if not total:
        log(f"列分片失败，先退出：{(p.stderr or p.stdout or '')[:120]}")
        return 1
    log(f"守护启动：{a.repo}/{a.prefix} · 共 {total} 片 · 目标 {a.max_gb} GB 文本 · name={a.name}")

    i = 0
    while i < total and not STOP:
        done = (RAW / a.name / f"part-{i:05d}.jsonl.gz").is_file()
        if done:
            i += 1
            continue
        #: 到目标体量就收工（用 gz 体积粗估：文本约为 gz 的 2.2 倍）
        gz = sum(f.stat().st_size for f in shard_files(a.name))
        if gz * 2.2 / 1e9 >= a.max_gb:
            log(f"达到目标体量（gz {human_gb(gz)} ≈ 文本 {gz*2.2/1e9:.2f} GB），收工")
            break
        for attempt in range(1, a.max_attempts + 1):
            if STOP:
                break
            log(f"抓第 {i} 片（第 {attempt}/{a.max_attempts} 次）")
            p = subprocess.run([sys.executable, "-u", "ops/fetch_shard.py",
                                "--repo", a.repo, "--prefix", a.prefix, "--name", a.name,
                                "--field", a.field, "--shard", str(i)],
                               cwd=str(workdir), capture_output=True, text=True)
            for line in (p.stdout or "").splitlines():
                log("  " + line)
            if p.returncode == 0:
                break
            err = (p.stderr or "").strip().splitlines()
            log(f"  失败 rc={p.returncode}：{(err[-1][:110] if err else '未知')}")
            wait = min(300.0, a.sleep * attempt)
            log(f"  退避 {wait:.0f}s 后重试")
            time.sleep(wait)
        else:
            log(f"第 {i} 片连续失败 {a.max_attempts} 次，跳过它先做后面的")
        i += 1

    files = shard_files(a.name)
    log(f"结束：{len(files)} 片落盘 · gz 合计 {human_gb(sum(f.stat().st_size for f in files))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
