# -*- coding: utf-8 -*-
"""核算 mid / decay 阶段各桶的有效占比与总轮数（2026-11-21）

输入：002 上的 quota（B token）+ _mix_v3.json
输出：每个桶 base/mid/decay 有效占比、到 100% 时的累计轮数
"""
import json
import pathlib

QUOTA = json.loads(pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json").read_text(encoding="utf-8"))["by_bucket"]
MIX = json.loads(pathlib.Path("<HOME>/repo/ops/train/_mix_v3.json").read_text(encoding="utf-8"))
BUDGET = 36.0
BASE_END, DECAY_START = 0.75, 0.93

Q = {k: v / 1e9 for k, v in QUOTA.items()}
total_q = sum(Q.values())


def shares(mult: dict) -> dict:
    w = {k: Q[k] * mult.get(k, 1.0) for k in Q}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


s_base = shares({})
s_mid = shares(MIX["mid"])
s_decay = shares(MIX["decay"])

tok_mid = BUDGET * (DECAY_START - BASE_END)
tok_dec = BUDGET * (1 - DECAY_START)
tok_base = BUDGET * BASE_END

rows = []
for k in Q:
    seen = s_base.get(k, 0) * tok_base + s_mid.get(k, 0) * tok_mid + s_decay.get(k, 0) * tok_dec
    passes = seen / Q[k] if Q[k] else 0
    rows.append((k, Q[k], s_base.get(k, 0), s_mid.get(k, 0), s_decay.get(k, 0), passes))

rows.sort(key=lambda r: -r[5])
print(f"总配额 {total_q:.2f}B（预算 {BUDGET}B）")
print(f"{'桶':16s}{'配额B':>8}{'base%':>8}{'mid%':>8}{'decay%':>9}{'总轮数':>9}")
for k, q, b, m, d, p in rows:
    flag = "  ← >1.2" if p > 1.2 else ("  ← <0.5" if p < 0.5 else "")
    print(f"{k:16s}{q:8.2f}{b*100:8.1f}{m*100:8.1f}{d*100:9.1f}{p:9.2f}{flag}")
