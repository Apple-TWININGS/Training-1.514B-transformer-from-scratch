# -*- coding: utf-8 -*-
"""本机常驻的**整点巡检**：每小时跑一次 `night_watch.py --quiet`，一行结论落盘。

为什么要在本机起一个常驻进程，而不是靠我在会话里每小时醒一次：
会话的自动轮次有上限，一轮最多阻塞 10 分钟 —— 撑不过一整夜。
训练侧真正要紧的自动化（N336 完工 → SFT → 评测）已经在老盒子上用 `nohup` 守着了；
这里补的是**独立、不依赖会话**的巡检记录：哪怕会话断了，第二天也能看这一夜的每小时状态。

产物：`docs/gpu-training/logs/night_hourly.log`（每行 `[mm-dd hh:mm] 三条腿进度 + 是否报警`）。

用法：
    python ops/_start_hourly.py          # 后台常驻
    python ops/_start_hourly.py --stop   # 停掉
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PIDF = ROOT / "ops" / "_hourly_loop.pid"

LOOP = '''# -*- coding: utf-8 -*-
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
        f.write(f"[{ts}] {msg}{extra}\\n")
    time.sleep(3600)
'''


def main() -> int:
    if "--stop" in sys.argv:
        if PIDF.is_file():
            pid = int(PIDF.read_text(encoding="utf-8").strip())
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
            PIDF.unlink(missing_ok=True)
            print(f"已停 {pid}")
        else:
            print("没有记录中的 pid")
        return 0

    loop = ROOT / "ops" / "_hourly_loop.py"
    loop.write_text(LOOP, encoding="utf-8")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    p = subprocess.Popen([sys.executable, "-X", "utf8", str(loop)], cwd=str(ROOT),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         stdin=subprocess.DEVNULL, creationflags=flags)
    PIDF.write_text(str(p.pid), encoding="utf-8")
    print(f"整点巡检已后台启动 pid {p.pid}（pid 文件 {PIDF.name}）")
    print(f"  记录：docs/gpu-training/logs/night_hourly.log（每小时一行）")
    print(f"  停止：python ops/_start_hourly.py --stop")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
