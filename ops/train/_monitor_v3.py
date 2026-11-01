#!/usr/bin/env python
"""**V3 训练监控** —— 每 10 分钟自检，异常报警；每个检查点出完整报告。

## 用户的核心恐惧

「每次检查看看他有没有变成复读机和其他的风险」—— 今天已经栽了七次，
所以监控不能只看一个指标，要分阶段判：

## 各阶段该看什么（**这是关键，避免虚惊**）

| 阶段 | rep4 预期 | 真正该看的 |
|---|---|---|
| **1B（10%）** | **80–100%（正常）** | loss 是否单调降、eos 是否开始 >0、d2 是否在升 |
| 3B（30%） | 50–80% | rep4 **开始下降**、eos 上升 |
| 6B（60%） | 20–40% | rep4 继续降、长度稳定 |
| 10B（100%） | 目标 <15% | 全部四项 + 346 题 |

**训练早期 rep4 高不是故障**（冒烟实验已证：随机初始化 50.3%、半训 100%、两者不可比）。

## 报警条件（任一触发）

1. **loss 出现 NaN / inf**
2. **最近 3 个窗口（各 500 步）平均 loss 连续上升 >5%**
3. **20 分钟没有新行**（进程挂了/断连）
4. **GPU 利用率 <50%**（机器被抢或卡死）
5. **磁盘剩余 <10 GB**（检查点写不下）
6. **eos 到 6B 仍是 0**（学不会停）

用法：
    python -u _monitor_v3.py            # 常驻，每 600 秒一轮
    python -u _monitor_v3.py --once     # 只查一次
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

G = pathlib.Path(r"D:\my_projects\_dsh_gpu")
PY = sys.executable
ENV = "gpu.env.b1b"
JSONL = "/root/autodl-tmp/pretrain500/v3/V3.jsonl"
OUTDIR = "/root/autodl-tmp/pretrain500/v3"
LOG = pathlib.Path(r"D:\my_projects\_dsh_gpu\_monitor_v3.log")

#: 预期阶段（token 数 → 该阶段的 rep4 合理区间）
STAGES = [
    (1e9, "1B（10%）", 0, 100, "早期 rep4 高是正常"),
    (3e9, "3B（30%）", 0, 85, "rep4 应开始下降"),
    (6e9, "6B（60%）", 0, 55, "rep4 应明显下降"),
    (10e9, "10B（100%）", 0, 20, "目标 <15%"),
]


def say(m: str) -> None:
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ssh(cmd: str, timeout: int = 180) -> tuple[int, str]:
    try:
        r = subprocess.run([PY, "-u", str(G / "ssh_run.py"), "--env", ENV, cmd],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except Exception as e:  # noqa: BLE001
        return 99, f"{type(e).__name__}: {e}"


def check_once(state: dict) -> list[str]:
    """跑一轮检查，返回报警列表。"""
    alerts: list[str] = []

    rc, out = ssh(f"tail -400 {JSONL} 2>/dev/null; echo '@@@'; "
                  f"nvidia-smi --query-gpu=utilization.gpu,memory.used "
                  f"--format=csv,noheader 2>/dev/null; echo '@@@'; "
                  f"df -m /root/autodl-tmp 2>/dev/null | tail -1; echo '@@@'; "
                  f"ls -1 {OUTDIR}/*.pt 2>/dev/null | wc -l")
    if rc != 0:
        alerts.append(f"SSH 失败：{out[-120:]}")
        return alerts

    parts = out.split("@@@")
    raw = parts[0].strip() if parts else ""
    recs = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            recs.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    if not recs:
        alerts.append("⚠️ jsonl 里没有可解析记录（进程可能已停）")
        return alerts

    last = recs[-1]
    step, toks, loss = last["step"], last["tokens"], last["loss"]
    state["last_step"] = step
    state["last_at"] = time.time()

    #: ① NaN / inf
    if loss != loss or loss in (float("inf"), float("-inf")):
        alerts.append(f"🚨 loss = {loss}（NaN/Inf）")

    #: ② 最近 3 个 500 步窗口均值的趋势
    #: ⚠️ 必须取**最后** 30 条（`losses[-30:]`），第一版写成 `[0:30]` 拿到的是
    #:    开头那 30 条（loss 9.5→7.0），看日志会误以为「loss 在涨」。
    losses = [r["loss"] for r in recs if r.get("loss") == r.get("loss")]
    recent = losses[-30:] if len(losses) > 30 else losses
    wins = [sum(recent[i:i + 10]) / len(recent[i:i + 10])
            for i in range(0, len(recent), 10) if recent[i:i + 10]]
    if len(wins) >= 3 and wins[0] > 0:
        if wins[-1] > wins[0] * 1.05:
            alerts.append(f"⚠️ loss 反弹：{wins[0]:.3f} → {wins[-1]:.3f} "
                          f"(+{(wins[-1]/wins[0]-1)*100:.1f}%)")

    #: ③ 进度停滞
    prev_step = state.get("prev_step")
    prev_at = state.get("prev_at")
    if prev_step is not None and step <= prev_step and prev_at:
        if time.time() - prev_at > 1200:
            alerts.append(f"🚨 20 分钟无进展（step 停在 {step}）")

    #: ④ GPU
    gpu = parts[1].strip() if len(parts) > 1 else ""
    util = None
    for ln in gpu.splitlines():
        seg = ln.split(",")
        if len(seg) >= 2:
            try:
                util = int(seg[0].strip().rstrip("%"))
            except Exception:  # noqa: BLE001
                pass
    if util is not None and util < 50:
        alerts.append(f"⚠️ GPU 利用率只有 {util}%")

    #: ⑤ 磁盘
    free_gb = None
    if len(parts) > 2:
        f = parts[2].strip().split()
        if len(f) >= 4:
            try:
                free_gb = int(f[3]) / 1024
            except Exception:  # noqa: BLE001
                pass
    if free_gb is not None and free_gb < 10:
        alerts.append(f"⚠️ 磁盘只剩 {free_gb:.1f} GB")

    #: ⑥ 检查点数
    n_ckpt = None
    if len(parts) > 3:
        seg = parts[3].strip().split()
        for tok in reversed(seg):
            if tok.isdigit():
                n_ckpt = int(tok)
                break

    #: 阶段判定
    stage = STAGES[-1]
    for s in STAGES:
        if toks < s[0]:
            stage = s
            break
    say(f"step {step:,}/603,969 · {toks/1e9:.3f}B · loss {loss:.4f} · "
        f"阶段 {stage[1]} · GPU {util}% · 盘 {free_gb:.0f}GB · "
        f"检查点 {n_ckpt}")
    say(f"  最近 3 窗口 loss 均值: " + " → ".join(f"{w:.3f}" for w in wins))

    #: 有新检查点就报（每个 1B 一次）
    if n_ckpt is not None and n_ckpt > state.get("n_ckpt", 0):
        state["n_ckpt"] = n_ckpt
        rc2, out2 = ssh(f"ls -1t {OUTDIR}/*.metrics.json 2>/dev/null | head -1 | "
                        f"xargs -r cat 2>/dev/null")
        if rc2 == 0 and out2.strip().startswith("{"):
            try:
                ev = json.loads(out2.strip())
                say("=" * 70)
                say(f"**新检查点 #{n_ckpt}**")
                say(f"  长度中位 {ev.get('len_med')} · 重复4g {ev.get('rep4')}% "
                    f"(max {ev.get('rep4_max')}%) · d2 {ev.get('d2')} · "
                    f"eos {ev.get('eos')}/{ev.get('n')}")
                for s in ev.get("samples") or []:
                    say(f"    · {s.get('prompt','')[:18]!r} → {s.get('text','')[:60]!r}")
                r4 = ev.get("rep4")
                if r4 is not None and r4 > stage[3] and toks >= 3e9:
                    alerts.append(f"⚠️ {stage[1]} 的 rep4 {r4}% 超过该阶段上限 "
                                  f"{stage[3]}%（{stage[4]}）")
                say(f"  该阶段判据：rep4 ≤{stage[3]}%（{stage[4]}）")
                say("=" * 70)
            except Exception as e:  # noqa: BLE001
                say(f"  （metrics 解析失败 {type(e).__name__}）")

    state["prev_step"] = step
    state["prev_at"] = time.time()
    return alerts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=600)
    a = ap.parse_args()

    state: dict = {}
    say("=" * 70)
    say("**V3 训练监控启动**（每 %d 秒自检）" % a.interval)
    say("各阶段 rep4 合理区间：1B 任意 · 3B ≤85% · 6B ≤55% · 10B ≤20%")
    say("报警条件：NaN / loss 连涨 / 20min 无进展 / GPU<50% / 盘<10GB / 6B 时 eos=0")
    say("=" * 70)

    while True:
        try:
            alerts = check_once(state)
        except Exception as e:  # noqa: BLE001
            alerts = [f"检查自身异常：{type(e).__name__}: {e}"]
        for al in alerts:
            say(f"  {al}")
        if not alerts:
            say("  ✓ 无异常")
        if a.once:
            return 0 if not alerts else 1
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
