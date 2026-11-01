# -*- coding: utf-8 -*-
"""训练日志的"人话尾巴"：把 jsonl 里的 step / loss / tok/s / ETA / val 排成表，适合截屏。

为什么不用 `tail -f`：日志是每 20 步一行的 **JSONL**，直接 tail 是一堆大括号，
截屏出来既看不出趋势也看不清数字。这里默认拉最后 N 行、按列对齐打印；
`--follow` 就每 10 秒刷新一屏（等于 tail -f，但可读）。

用法：
    python ops/log_tail.py --arm M500            # 打印 500M 的 M500 腿最后 12 行
    python ops/log_tail.py --arm M500 --follow   # 一直跟（Ctrl+C 退出）
    python ops/log_tail.py --arm all             # 三条腿一起，各一小段
    python ops/log_tail.py --arm M500 --n 8 --raw   # 想看原始 JSON 就用 --raw

⚠️ 只读：通过 `_dsh_gpu/ssh_run.py` 跑 `tail -n`，不写盒子、不碰训练进程。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SSH = ROOT.parent / "_dsh_gpu" / "ssh_run.py"
ENV_A = str(ROOT.parent / "_dsh_gpu" / "gpu.env.nma1b")     #: 500M 那台（2×A800）
ENV_B = str(ROOT.parent / "_dsh_gpu" / "gpu.env.oldbox")    #: 336M 那台（老 A800）
ARMS = {
    "M500": (ENV_A, "/root/autodl-tmp/pretrain500/M500.jsonl", "M500  modern+Muon  500M"),
    "M500L": (ENV_B if False else ENV_A, "/root/autodl-tmp/pretrain500/M500L.jsonl", "M500L legacy+AdamW 509M"),
    "N336": (ENV_B, "/root/autodl-tmp/n336/N336.jsonl", "N336  modern+Muon  336M 含代码"),
}


def fetch(env: str, path: str, n: int) -> list[str]:
    script = ROOT / "ops" / "_tail_tmp.sh"
    script.write_text(f"set -u\ntail -n {n} {path} 2>/dev/null || echo '@@MISSING'\n", encoding="utf-8")
    out = subprocess.run([sys.executable, str(SSH), "--env", env, "-f", str(script)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    return [x for x in out.stdout.splitlines() if x.strip() and not x.startswith("[exit code:")]


def fmt(name: str, lines: list[str], raw: bool) -> str:
    if not lines or lines[0] == "@@MISSING":
        return f"{name}\n  （还没有日志 / 路径不对）"
    if raw:
        return f"{name}\n" + "\n".join("  " + x for x in lines)
    recs, vals = [], []
    for x in lines:
        try:
            d = json.loads(x)
        except json.JSONDecodeError:
            continue
        recs.append(d)
        if "val_mean" in d:
            vals.append(d["val_mean"])
    if not recs:
        return f"{name}\n  （日志里还没有可解析的行）"
    losses = [r["loss"] for r in recs if isinstance(r.get("loss"), (int, float))]
    med = statistics.median(losses) if losses else float("nan")
    head = f"{name}"
    body = [f"  {'step':>7s} {'进度':>6s} {'loss':>7s} {'tok/s':>7s} {'ETA(h)':>7s} {'grad':>6s} {'峰值GB':>6s}"]
    body.append("  " + "-" * 54)
    for r in recs:
        body.append(f"  {r.get('step', 0):>7d} {r.get('pct', 0):>5.2f}% {r.get('loss', float('nan')):>7.4f} "
                    f"{r.get('tok_per_s', 0):>7d} {r.get('eta_h', 0):>7.2f} "
                    f"{r.get('grad_norm', float('nan')):>6.3f} {r.get('peak_gb', 0):>6.1f}")
    last = recs[-1]
    tail = (f"  近 {len(losses)} 行 loss 中位 {med:.4f} · 最低 {min(losses):.4f}"
            if losses else "")
    if vals:
        tail += f" · val_mean 最新 {vals[-1]:.4f}（本段最低 {min(vals):.4f}，{len(vals)} 次）"
    if last.get("of"):
        tail += f"\n  总步数 {last['of']:,} · 已走 {last.get('step', 0)/last['of']*100:.2f}%"
    return head + "\n" + "\n".join(body) + "\n" + tail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="all", choices=list(ARMS) + ["all"])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--interval", type=float, default=10.0)
    a = ap.parse_args()

    names = list(ARMS) if a.arm == "all" else [a.arm]
    while True:
        stamp = time.strftime("%H:%M:%S")
        print(f"\n{'=' * 62}\n  训练日志 · {stamp}  （N={a.n}，只读）\n{'=' * 62}")
        for nm in names:
            env, path, label = ARMS[nm]
            print()
            print(fmt(label, fetch(env, path, a.n), a.raw))
        if not a.follow:
            return 0
        sys.stdout.flush()
        time.sleep(a.interval)


if __name__ == "__main__":
    raise SystemExit(main())
