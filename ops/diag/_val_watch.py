# -*- coding: utf-8 -*-
"""等到 step >= TARGET 自动跑 val loss（v2：双测 + 异常判据）（2026-11-13）

v1 的教训：521,500 那次跑出 3.7029，而 500 步前 3.3418、之后 524,000 又回到 3.3779。
同参数同种子、三分钟内差异 0.36 —— 属于**测量异常**（后台进程 + 显存压力 + 与训练抢 GPU），
不是模型变差。v2 加两道保护：
  ① 连续测两次（不同 seed），两者差 > 0.08 视为不可信，标记后重试
  ② 只有两次结果接近才写"可信"行；否则写 SURGE_SUSPECT 行，不参与趋势判断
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


def measure(seed: int, tag: str) -> float | None:
    r = subprocess.run(
        ["/root/miniconda3/bin/python", "-u", "ops/eval/val_loss.py",
         "--ckpt", CKPT, "--n-batches", "200", "--batch", "4", "--seq", "1024",
         "--seed", str(seed), "--tag", tag],
        cwd="/root/repo", capture_output=True, text=True)
    for line in (r.stdout or "").split("\n"):
        if "val_loss" in line:
            try:
                return float(line.split("val_loss")[1].split()[0])
            except Exception:
                pass
    return None


def main() -> None:
    OUT.write_text(f"watcher v2 启动 {time.strftime('%F %T')} · 目标 step {TARGET:,}\n", encoding="utf-8")
    while True:
        step = last_step()
        HB.write_text(f"{time.strftime('%F %T')} step={step}\n", encoding="utf-8")
        if step >= TARGET:
            with OUT.open("a", encoding="utf-8") as f:
                f.write(f"\n到达 step {step} · 双测开始 {time.strftime('%T')}\n")
                a = measure(0, f"watch2a_{TARGET}")
                b = measure(7, f"watch2b_{TARGET}")
                f.write(f"seed0={a} seed7={b}\n")
                if a and b and abs(a - b) <= 0.08:
                    f.write(f"可信：{a:.4f} / {b:.4f}（差 {abs(a-b):.3f}）\n")
                else:
                    f.write(f"SURGE_SUSPECT：两次不一致（{a} / {b}）→ 不参与趋势判断，需人工复测\n")
                f.write(f"完成 {time.strftime('%F %T')}\n")
            break
        time.sleep(600)


if __name__ == "__main__":
    main()
