# -*- coding: utf-8 -*-
"""分桶 loss 滚动面板（旁路进程，不碰训练进程）。

每 5 分钟读一次 log.jsonl，按「窗口 = 5000 步」聚合每个桶的 loss 中位数，
与上一个窗口对比，把表格追加到 /root/_perbucket.log。

为什么做成旁路：改训练脚本要重启（丢 ≤500 步 + 3~5 分钟），
而这件事只需要读日志 —— 旁路零风险。
"""
from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict

LOG = "/root/autodl-tmp/ckpt_31b_v2/log.jsonl"
OUT = "/root/_perbucket.log"
WINDOW = 5000          #: 每个统计窗口的步数
RECENT = 3             #: 展示最近几个窗口
SLEEP = 300            #: 每 5 分钟刷新


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if "step" in d and "loss" in d:
                rows.append(d)
    return rows


def panel(rows):
    if not rows:
        return "（没有日志）"
    last = max(r["step"] for r in rows)
    ci = last // WINDOW
    wins = [ci - i for i in range(RECENT - 1, -1, -1)]
    stat = {}                       #: (window, bucket) -> [loss...]
    for r in rows:
        w = r["step"] // WINDOW
        if w in wins:
            stat.setdefault((w, r.get("bucket", "?")), []).append(r["loss"])
    buckets = sorted({b for (_w, b) in stat})
    lines = [f"=== 分桶 loss 面板 · 截至 step {last:,} · 窗口 {WINDOW:,} 步 ===",
             f"{'桶':<16}" + "".join(f"{w*WINDOW//1000:>9}k" for w in wins) + "   最近变化"]
    for b in buckets:
        cells, meds = [], []
        for w in wins:
            v = stat.get((w, b), [])
            if v:
                m = statistics.median(v)
                meds.append(m)
                cells.append(f"{m:7.3f}({len(v):>2})")
            else:
                cells.append(f"{'—':>10}")
        d = (meds[-1] - meds[-2]) if len(meds) >= 2 else 0.0
        arrow = "↑" if d > 0.05 else ("↓" if d < -0.05 else "→")
        lines.append(f"{b:<16}" + "".join(f"{c:>9}" for c in cells) + f"   {arrow} {d:+.3f}")
    return "\n".join(lines)


def main():
    seen = 0
    while True:
        try:
            rows = load(LOG)
            if len(rows) != seen:
                seen = len(rows)
                txt = panel(rows)
                with open(OUT, "a", encoding="utf-8") as f:
                    f.write(f"\n[{time.strftime('%F %T')}] {len(rows):,} 条记录\n{txt}\n")
                print(txt, flush=True)
        except Exception as e:                       # noqa: BLE001
            print("面板出错:", type(e).__name__, e, flush=True)
        time.sleep(SLEEP)


if __name__ == "__main__":
    main()
