# -*- coding: utf-8 -*-
"""给 500M 做「剂量梯度」子集：60k / 120k / 200k，分层抽样（2026-11-13）

原因：200k 条对 500M 是 0.6% 的预训练量，不会"崩"，但**可能把复读/冗长学进去**。
用 60k（≈arm8 的 65k 规模）与 120k 做剂量对照，才能说是"数据量带来的"而不是"数据本身"。

分层规则：
  · 行为型（tool/format/refusal/honesty/eq/creative）保底占比 ≥20%
  · 其余按原分布抽样
输出：/root/autodl-tmp/sft/arms500/dose_{60k,120k}.json（pro 与 gen 各一份）
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import os
import random

SRC = "/root/autodl-tmp/sft/arms500"
OUT = "/root/autodl-tmp/sft/arms500"
BEHAV = ("tool_", "format", "refusal", "honesty", "eq", "creative")


def is_behav(tag: str) -> bool:
    return any(tag.startswith(b) for b in BEHAV)


def sample(rows, n, rnd):
    behav = [r for r in rows if is_behav(str(r.get("tag", "")))]
    other = [r for r in rows if not is_behav(str(r.get("tag", "")))]
    rnd.shuffle(behav)
    rnd.shuffle(other)
    n_behav = min(len(behav), max(int(n * 0.20), 0))
    n_other = n - n_behav
    picked = behav[:n_behav] + other[:n_other]
    if len(picked) < n:                       #: 行为型不够就补 other
        picked += other[n_other:n_other + (n - len(picked))]
    rnd.shuffle(picked)
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    rnd = random.Random(20261113)
    for base in ("pro", "gen"):
        p = os.path.join(SRC, f"arm_B_{base}.json")
        if not os.path.isfile(p):
            print(f"缺 {p}")
            continue
        rows = json.load(io.open(p, encoding="utf-8"))["sft"]
        print(f"\n{base}: {len(rows):,} 条")
        for n in (60_000, 120_000):
            if n >= len(rows):
                continue
            sub = sample(rows, n, rnd)
            tags = collections.Counter(r.get("tag", "?") for r in sub)
            nb = sum(v for k, v in tags.items() if is_behav(k))
            print(f"  dose_{n//1000}k: {len(sub):,} · 行为型 {nb:,}（{nb/len(sub):.0%}）"
                  f" · top {tags.most_common(4)}")
            if a.apply:
                out = os.path.join(OUT, f"dose_{n//1000}k_{base}.json")
                json.dump({"sft": sub}, io.open(out, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"    已写 {out}")
    if not a.apply:
        print("\n（dry-run）")


if __name__ == "__main__":
    main()
