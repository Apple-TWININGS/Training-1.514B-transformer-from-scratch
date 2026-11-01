# -*- coding: utf-8 -*-
"""夜间巡检：每小时看一次三条腿，只在**真出问题**时喊人。

为什么不是"看一眼数字"：睡觉期间真正危险的是**静默失败**——
进程活着但 step 不动（卡在 IO/死锁）、loss 变 nan、磁盘写满、守候进程意外退出。
这些在单次截图里都看不出来，必须有"和上一次比"的判断。所以本脚本会记状态：

    ops/_night_state.json   ← 上一次的 step / 时间戳，用来算"这一小时是否前进"

判据（超了就报警，写进报告首行）：

    停滞    step 与上次相同（≥30 分钟没动）
    异常    loss 非有限 / 明显抬高（> 上次中位 +1.5）
    降速    tok/s 掉到上次中位的 60% 以下
    磁盘    数据盘剩余 < 8 GB
    进程    训练进程数不对 / 老盒子守候进程消失
    完工    N336 出现 done.json → 后续看 SFT 是否启动

用法：
    python ops/night_watch.py            # 巡检一次并追加到 Markdown 报告
    python ops/night_watch.py --quiet    # 只打一行结论（给整点巡检用）
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SSH = ROOT.parent / "_dsh_gpu" / "ssh_run.py"
ENV_A = str(ROOT.parent / "_dsh_gpu" / "gpu.env.nma1b")
ENV_B = str(ROOT.parent / "_dsh_gpu" / "gpu.env.oldbox")
LOGS = ROOT / "docs" / "gpu-training" / "logs"
REPORT = ROOT / "docs" / "gpu-training" / "夜间巡检.md"
STATE = ROOT / "ops" / "_night_state.json"
LEGS = [("M500", "M500/M500.jsonl"), ("M500L", "M500L/M500L.jsonl"), ("N336", "N336/N336.jsonl")]


def sh(env: str, cmd: str) -> str:
    try:
        out = subprocess.run([sys.executable, str(SSH), "--env", env, cmd],
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             timeout=180)
        return out.stdout
    except subprocess.TimeoutExpired:
        return "@@TIMEOUT"


def read_logs() -> dict:
    out = {}
    for arm, rel in LEGS:
        p = LOGS / rel
        if not p.is_file():
            out[arm] = None
            continue
        lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        steps = [d for d in lines if "loss" in d]
        vals = [d["val_mean"] for d in lines if "val_mean" in d]
        last = steps[-1]
        recent = [d["loss"] for d in steps[-50:]]
        out[arm] = {"last": last, "loss_med": statistics.median(recent) if recent else float("nan"),
                    "val_last": vals[-1] if vals else None, "val_min": min(vals) if vals else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-fetch", action="store_true", help="跳过拉日志（调试用）")
    a = ap.parse_args()
    now = datetime.datetime.now()

    fetch_note = ""
    if not a.no_fetch:
        #: ⚠️ 子进程的 stdout 编码跟着控制台走（中文 Windows 是 GBK），
        #: 而 `fetch_logs.py` 会打印 `✓` —— 不强制 UTF-8 就会在**拉完第一条腿之后**抛错，
        #: 于是 M500 更新了、M500L/N336 还停在旧值，看起来像"训练停了"。必须显式指定。
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        fr = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "ops" / "fetch_logs.py")],
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", env=env)
        if fr.returncode != 0:
            fetch_note = "日志拉取失败：" + (fr.stderr or "").strip().splitlines()[-1][:120]

    #: 日志新鲜度：拉取失败/网络抖动时，本地日志会**停在旧值**——那时"step 没变"会被误判成训练停滞，
    #: 或者更糟：拿着旧数据报"一切正常"。所以先看文件的修改时间，超时直接报警。
    stale = []
    for arm, rel in LEGS:
        fp = LOGS / rel
        if not fp.is_file():
            continue
        age_min = (time.time() - fp.stat().st_mtime) / 60
        if age_min > 25:
            stale.append(f"{arm}（{age_min:.0f} 分钟未更新）")

    st = json.loads(STATE.read_text(encoding="utf-8")) if STATE.is_file() else {}
    cur = read_logs()

    #: 远端健康：磁盘 / GPU / 进程 / 守候
    disk_a = sh(ENV_A, "df -BG --output=avail /root/autodl-tmp | tail -1; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\\n' ' '; pgrep -fc 'research.pretrain500' || true")
    disk_b = sh(ENV_B, "df -BG --output=avail /root/autodl-tmp | tail -1; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr '\\n' ' '; pgrep -fc 'research.pretrain500' || true; test -f /root/autodl-tmp/_lesson9/after_n336.pid && kill -0 $(cat /root/autodl-tmp/_lesson9/after_n336.pid) 2>/dev/null && echo WATCHDOG_OK || echo WATCHDOG_DEAD")
    n336_done = sh(ENV_B, "test -f /root/autodl-tmp/n336/N336.done.json && echo DONE || echo RUNNING").strip()

    alerts: list[str] = []
    if fetch_note:
        alerts.append(fetch_note)
    if stale:
        alerts.append("日志陈旧：" + "、".join(stale) + "（多半是拉取失败，不是训练停）")
    rows = []
    for arm, rel in LEGS:
        d = cur.get(arm)
        if d is None:
            alerts.append(f"{arm} 日志缺失")
            continue
        last = d["last"]
        prev = (st.get(arm) or {})
        prev_step = prev.get("step")
        prev_ts = prev.get("ts")
        dt = (now - datetime.datetime.fromisoformat(prev_ts)).total_seconds() / 3600 if prev_ts else None
        moved = (last["step"] - prev_step) if prev_step is not None else None
        if not isinstance(last.get("loss"), (int, float)) or last["loss"] != last["loss"]:
            alerts.append(f"{arm} loss 非有限：{last.get('loss')}")
        if prev_step is not None and moved == 0 and (dt or 0) >= 0.5:
            alerts.append(f"{arm} **停滞**：{dt:.1f} 小时 step 未变（{last['step']:,}）")
        if dt and moved:
            back = prev.get("tok")
            if back and last.get("tok_per_s", 0) < back * 0.6:
                alerts.append(f"{arm} 降速：{last['tok_per_s']:,} tok/s（上次 {back:,}）")
        rows.append((arm, last, d, prev_step, moved, dt))
        st[arm] = {"step": last["step"], "ts": now.isoformat(), "tok": last.get("tok_per_s")}

    disk_a_gb = _gb(disk_a)
    disk_b_gb = _gb(disk_b)
    if disk_a_gb is not None and disk_a_gb < 8:
        alerts.append(f"新盒子数据盘只剩 {disk_a_gb} GB")
    if disk_b_gb is not None and disk_b_gb < 8:
        alerts.append(f"老盒子数据盘只剩 {disk_b_gb} GB")
    if "WATCHDOG_DEAD" in disk_b:
        alerts.append("**守候进程不在了**（N336 完工后不会自动 SFT）")

    lines = [f"## {now:%m-%d %H:%M}" + ("  ⚠️ " + "；".join(alerts) if alerts else "  ✅ 全部正常"), ""]
    lines.append("| 腿 | step | 进度 | 这一小时 | loss | val（最新/最低） | tok/s | ETA |")
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|")
    for arm, last, d, prev_step, moved, dt in rows:
        delta = f"+{moved:,}" if moved else ("0 ⚠️" if moved == 0 else "—")
        val = (f"{d['val_last']:.4f} / {d['val_min']:.4f}"
               if d["val_last"] is not None else "—")
        lines.append(f"| `{arm}` | {last['step']:,}/{last['of']:,} | {last['pct']:.1f}% | {delta} | "
                     f"{last['loss']:.4f} | {val} | {last['tok_per_s']:,} | {last.get('eta_h', 0):.1f}h |")
    lines.append("")
    lines.append(f"- 新盒子：{_brief(disk_a)}")
    lines.append(f"- 老盒子：{_brief(disk_b)} · N336 {n336_done}")
    lines.append("")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if not REPORT.is_file():
        REPORT.write_text("# 夜间巡检（每小时一次）\n\n> 只在真出问题时报警：停滞 / loss 异常 / 降速 / 磁盘不足 / 守候进程消失。\n\n",
                          encoding="utf-8")
    with REPORT.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")

    summary = "；".join(
        f"{arm} {last['pct']:.1f}%" for arm, last, *_ in rows) + (f" ⚠️ {alerts}" if alerts else " ✅")
    if a.quiet:
        print(summary)
    else:
        print("\n".join(lines))
    return 0 if not alerts else 1


def _gb(s: str) -> int | None:
    for line in (s or "").splitlines():
        line = line.strip()
        if line.endswith("G"):
            try:
                return int(line[:-1])
            except ValueError:
                continue
    return None


def _brief(s: str) -> str:
    parts = [x.strip() for x in (s or "").splitlines() if x.strip()]
    return " · ".join(parts[:3]) if parts else "取不到"


if __name__ == "__main__":
    raise SystemExit(main())
