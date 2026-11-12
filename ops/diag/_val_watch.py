# -*- coding: utf-8 -*-
"""等到 step >= TARGET 自动跑一次 val loss（2026-11-13）

为什么用 Python 而不是 bash：
  上一版 bash 里用 `sed` 从 log.jsonl 抠 step，经 SSH 传参转义后失效，
  而且 setsid 启动的进程秒退（日志为空）。Python 直接 json.loads，稳。
每 10 分钟检查一次，心跳写 /root/_val_watch_heartbeat。
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import time

LOG = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
OUT = pathlib.Path("/root/_val_at_522k.txt")
HB = pathlib.Path("/root/_val_watch_heartbeat")
TARGET = 522_000
CKPT = "/root/autodl-tmp/ckpt_31b_v2/latest.pt"


def last_step() -> int:
    try:
        with LOG.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 4000))
            lines = f.read().decode("utf-8", "replace").strip().split("\n")
        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            try:
                return int(json.loads(line).get("step", 0))
            except Exception:
                continue
    except Exception:
        pass
    return 0


def main() -> None:
    OUT.write_text(f"watcher 启动 {time.strftime('%F %T')} · 目标 step {TARGET:,}\n", encoding="utf-8")
    while True:
        step = last_step()
        HB.write_text(f"{time.strftime('%F %T')} step={step}\n", encoding="utf-8")
        if step >= TARGET:
            with OUT.open("a", encoding="utf-8") as f:
                f.write(f"\n到达 step {step} · 开始跑 val loss {time.strftime('%T')}\n")
                f.flush()
                r = subprocess.run(
                    ["/root/miniconda3/bin/python", "-u", "ops/eval/val_loss.py",
                     "--ckpt", CKPT, "--n-batches", "200", "--batch", "4", "--seq", "1024",
                     "--seed", "0", "--tag", f"check_{TARGET}"],
                    cwd="/root/repo", capture_output=True, text=True)
                f.write(r.stdout[-2000:])
                f.write(r.stderr[-1000:])
                f.write(f"\n完成 {time.strftime('%F %T')}\n")
            break
        time.sleep(600)


if __name__ == "__main__":
    main()
