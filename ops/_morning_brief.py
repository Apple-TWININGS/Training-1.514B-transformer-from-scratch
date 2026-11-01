# -*- coding: utf-8 -*-
"""早间小结：一夜过去，用一条命令把「发生了什么」讲清楚。

为什么需要它：夜里有两个独立来源——本机的整点巡检记录（`logs/night_hourly.log`）
和三条腿的训练日志（`logs/*/*.jsonl`）；再加上 N336 完工后自动跑的 SFT/评测产物。
分开看会漏，所以这里合成一页：

    1. 巡检摘要：每小时一行，标出**唯一有 ⚠️ 的行**（没有就是真的一夜无事）
    2. 三条腿：这一夜的起点/终点 step、val 最低值、当前 ETA
    3. N336S：若 SFT/评测已出结果，直接调用 `_report_n336s.py` 的结论

用法：
    python ops/_morning_brief.py
    python ops/_morning_brief.py --md docs/gpu-training/早间小结.md   # 顺便落盘
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOGS = ROOT / "docs" / "gpu-training" / "logs"
HOURLY = LOGS / "night_hourly.log"
LEGS = [("M500", "M500/M500.jsonl"), ("M500L", "M500L/M500L.jsonl"), ("N336", "N336/N336.jsonl")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    out: list[str] = ["# 早间小结", "", f"生成时间：{datetime.datetime.now():%m-%d %H:%M}", ""]

    #: ① 巡检摘要
    out.append("## 一、整点巡检（每小时一行）")
    out.append("")
    if HOURLY.is_file():
        lines = [x.strip() for x in HOURLY.read_text(encoding="utf-8").splitlines() if x.strip()]
        bad = [x for x in lines if "⚠️" in x]
        out.append(f"共 {len(lines)} 次记录；报警 {len(bad)} 次。")
        out.append("")
        out.append("```")
        out += lines
        out.append("```")
    else:
        out.append("（没有巡检记录：常驻进程可能没起来，`python ops/_start_hourly.py`）")
    out.append("")

    #: ② 三条腿一夜的变化
    out += ["## 二、三条训练腿", "", "| 腿 | 日志起点 | 现在 | 进度 | val 最低 | 当前 ETA |", "|---|---:|---:|---:|---:|---:|"]
    for arm, rel in LEGS:
        p = LOGS / rel
        if not p.is_file():
            out.append(f"| `{arm}` | — | — | — | — | — |")
            continue
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        steps = [d for d in rows if "loss" in d]
        vals = [d["val_mean"] for d in rows if "val_mean" in d]
        first, last = steps[0], steps[-1]
        eta = last.get("eta_h") or 0
        done = datetime.datetime.now() + datetime.timedelta(hours=eta)
        out.append(f"| `{arm}` | {first['step']:,} | {last['step']:,} | {last['pct']:.2f}% | "
                   f"{min(vals):.4f} | {done:%m-%d %H:%M} |" if vals else
                   f"| `{arm}` | {first['step']:,} | {last['step']:,} | {last['pct']:.2f}% | — | {done:%m-%d %H:%M} |")
    out.append("")

    #: ③ N336S 的结论（脚本自己会判断有没有结果）
    out += ["## 三、N336S（N336 完工后自动 SFT 的产物）", ""]
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "ops" / "_report_n336s.py"), "--local"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
    out.append("```")
    out += (r.stdout or r.stderr or "（无输出）").strip().splitlines()
    out.append("```")

    text = "\n".join(out) + "\n"
    print(text)
    if a.md:
        p = pathlib.Path(a.md)
        if not p.is_absolute():
            p = ROOT / p
        p.write_text(text, encoding="utf-8")
        print(f"\n→ {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
