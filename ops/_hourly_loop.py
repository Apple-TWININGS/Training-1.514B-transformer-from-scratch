# -*- coding: utf-8 -*-
"""整点巡检循环（由 `_start_hourly.py` 以分离进程启动，不要手动前台跑一整夜）。"""
import datetime
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "gpu-training" / "logs" / "night_hourly.log"
while True:
    ts = datetime.datetime.now().strftime("%m-%d %H:%M")
    try:
        r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "ops" / "night_watch.py"),
                            "--quiet"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=900,
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        line = (r.stdout or r.stderr or "").strip().splitlines()
        msg = line[-1] if line else f"exit {r.returncode}"
    except subprocess.TimeoutExpired:
        msg = "巡检超时（900 秒）"
    #: N336S 一出现结果就把结论也写一行（这样"一夜的日志"自己能回答"新 336M 到底行不行"）
    extra = ""
    try:
        rr = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "ops" / "_report_n336s.py")],
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=600, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        rows = [x.strip() for x in (rr.stdout or "").splitlines() if "％" in x or "%" in x]
        if rows:
            extra = " ｜ N336S " + " · ".join(r.split("（")[0].strip() + "=" + r.split()[-1]
                                             for r in rows[:4] if len(r.split()) > 1)
    except subprocess.TimeoutExpired:
        extra = " ｜ N336S 取报告超时"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}{extra}\n")
    time.sleep(3600)
