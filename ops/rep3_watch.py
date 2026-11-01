# -*- coding: utf-8 -*-
"""rep-3 看护进程：盯着权重目录，**权重一更新就跑一次复读检测**，越线就报警。

为什么用"看护"而不是改训练脚本：训练脚本（`research/pretrain500.py`）是长时间运行的，
往里插生成逻辑有把训练搞挂的风险；而训练本来就会往 `<tag>.latest.pt` 落盘，
所以"文件一变就测"等价于"每 N 步测一次"，且**零侵入**。

用法（训练机，nohup 起）：
    nohup python -u ops/rep3_watch.py \
        --dir /root/autodl-tmp/pretrain500 --pattern 'M500*.pt' \
        --out /root/autodl-tmp/_lesson9/rep3.jsonl \
        --alert /root/autodl-tmp/_lesson9/rep3.alert.json \
        --interval 600 > /root/autodl-tmp/_lesson9/rep3_watch.log 2>&1 &

报警怎么被看到：
    · 进程日志里出现 `[ALERT]`；
    · `--alert` 文件每次覆盖成最新触发的那批（`ops/watch_alerts.py` 会读它）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time


def log(m: str) -> None:
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pattern", default="*.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--alert", required=True)
    ap.add_argument("--interval", type=float, default=600)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    d = pathlib.Path(a.dir)
    seen: dict[str, float] = {}
    log(f"看护启动：{d}/{a.pattern} · 每 {a.interval:.0f}s 扫一次")

    while True:
        for p in sorted(d.glob(a.pattern)):
            try:
                mt = p.stat().st_mtime
            except OSError:
                continue
            if seen.get(p.name) == mt:
                continue
            seen[p.name] = mt
            log(f"检测 {p.name}（mtime {time.strftime('%H:%M', time.localtime(mt))}）")
            rc = subprocess.run(
                [sys.executable, "-u", "ops/rep3_check.py", "--ckpt", str(p),
                 "--n", str(a.n), "--json-out", a.out, "--alert-file", a.alert,
                 "--device", a.device],
                cwd=str(pathlib.Path(__file__).resolve().parent.parent),
                capture_output=True, text=True).returncode
            if rc == 2:
                log(f"  ⚠ {p.name} 触发复读报警（详见 {a.alert}）")
            elif rc != 0:
                log(f"  ! {p.name} 检测失败 rc={rc}")
        time.sleep(a.interval)


if __name__ == "__main__":
    raise SystemExit(main())
