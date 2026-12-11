#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pilot lr 曲线自检：按训练器公式离线算期望值，再（可选）逐行对照真实 log.jsonl。

公式与共享训练器的 RELWARM 补丁逐字一致：
    warm = min(1.0, F0 + (1-F0) * max(0, step - S0) / warmup)
    frac = step / total_steps
    if frac >= B1:  scale = warm * max(0.05, 1 - (frac-B1)/(1-B1))
    else:           scale = warm
    lr = LR * scale

验收（lead 口径，偏离 >10% 即 exit 1）：
  step 220,251 lr ≈ 5.0e-6 · step 220,451 lr ≈ 2.0e-5 · step 221,775 lr ≈ 1.0e-6

用法：
    python ops/train/_check_pilot_lr.py --simulate
    python ops/train/_check_pilot_lr.py --log /root/autodl-tmp/ckpt_know_pilotA/log.jsonl
    python ops/train/_check_pilot_lr.py --simulate --log ...      # 两件事都做
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

PER_STEP = 3 * 4096 * 2 * 8
TOKENS = 43.6027392e9
TOTAL = int(TOKENS // PER_STEP)          # 221,775
LR = 2e-5
WARMUP = 200
B1 = 0.99931
S0 = 220251
F0 = 0.25
STEP0 = 220250
TOL = 0.10

CHECKS = [(S0, 5.0e-6), (S0 + 200, 2.0e-5), (TOTAL, 1.0e-6)]


def lr_at(step: int) -> float:
    warm = min(1.0, F0 + (1.0 - F0) * max(0, step - S0) / max(1, WARMUP))
    frac = step / max(1, TOTAL)
    if frac >= B1:
        tail = (frac - B1) / max(1e-9, 1 - B1)
        scale = warm * max(0.05, 1.0 - tail)
    else:
        scale = warm
    return LR * scale


def check_point(lr: float, want: float, tag: str) -> bool:
    dev = abs(lr - want) / want
    ok = dev <= TOL
    print(f"  {'OK ' if ok else 'FAIL'} {tag}: lr={lr:.6g} 期望 {want:.6g} 偏差 {dev*100:.1f}%")
    return ok


def simulate() -> bool:
    print(f"per_step={PER_STEP:,} total_steps={TOTAL:,} 训练步数={TOTAL-STEP0:,} "
          f"tokens={(TOTAL-STEP0)*PER_STEP/1e6:.1f}M")
    print("== 离线期望曲线 ==")
    ok = True
    for s, w in CHECKS:
        ok &= check_point(lr_at(s), w, f"step {s:,}")
    print(f"  decay 起点 = step {int(B1*TOTAL)+1:,}（最后 {TOTAL-int(B1*TOTAL)} 步衰减）")
    return ok


def check_log(path: pathlib.Path) -> bool:
    """逐行核对 log.jsonl 里的 lr。最后一行可能是写了一半的（训练中读），只忽略它。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    rows, bad = [], []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            bad.append((i + 1, line[:80]))
    if bad:
        last_idx = len(lines)
        #: 只有「最后一行解析失败」可以当写了一半；其它坏行 → fail
        real_bad = [(n, t) for n, t in bad if n != last_idx]
        if real_bad:
            print(f"  FAIL log 有 {len(real_bad)} 条坏行（非末行）：{real_bad[:2]}")
            return False
        print(f"  WARN 忽略末行写了一半的 JSON（{bad[-1][1]!r}）")
    rows = [r for r in rows if isinstance(r, dict) and "lr" in r and "step" in r]
    if len(rows) < 3:
        print(f"  FAIL log 里只有 {len(rows)} 条可用的 lr 行，不足以核验")
        return False

    print(f"== 真实 log：{len(rows)} 条 lr 行 · step {rows[0]['step']} → {rows[-1]['step']} ==")
    ok = True
    #: 1) 逐行：log 的 lr 必须逐点等于训练器公式
    worst = (-1.0, None)
    for r in rows:
        want = lr_at(int(r["step"]))
        dev = abs(float(r["lr"]) - want) / max(want, 1e-12)
        if dev > worst[0]:
            worst = (dev, int(r["step"]))
    print(f"  逐行最大偏差 {worst[0]*100:.2f}%（step {worst[1]}）· 容忍 {TOL*100:.0f}%")
    ok &= worst[0] <= TOL
    #: 2) 曲线形状：必须真的到过 2e-5 峰值、也真的落到 1e-6 地板
    mx = max(rows, key=lambda r: float(r["lr"]))
    mn = min(rows, key=lambda r: float(r["lr"]))
    ok &= check_point(float(mx["lr"]), 2.0e-5, f"最高 lr（step {mx['step']}）")
    ok &= check_point(float(mn["lr"]), 1.0e-6, f"最低 lr（step {mn['step']}）")
    #: 3) 起点：还在 re-warmup 段内（log-every 10 → 首行在 step0+10 附近）
    _first = float(rows[0]["lr"])
    _ok = 4.0e-6 <= _first <= 8.0e-6
    print(f"  {'OK ' if _ok else 'FAIL'} 首行 lr={_first:.6g}（re-warmup 段，期望 4e-6~8e-6）")
    ok &= _ok
    #: 4) 必须跑到终点附近
    if int(rows[-1]["step"]) < TOTAL - 100:
        print(f"  FAIL log 最后一行 step {rows[-1]['step']} 距终点 {TOTAL} 太远（>100 步）")
        ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    if not a.simulate and not a.log:
        ap.error("至少给 --simulate 或 --log")
    ok = True
    if a.simulate:
        ok &= simulate()
    if a.log:
        p = pathlib.Path(a.log)
        if not p.is_file():
            print(f"FAIL log 不存在: {p}")
            return 1
        ok &= check_log(p)
    print("== 全部通过 ==" if ok else "== 有 FAIL ==")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
