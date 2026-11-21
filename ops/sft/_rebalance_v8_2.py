# -*- coding: utf-8 -*-
"""v8.2：按目标比例重排 v8.1（2026-11-21）

v8.1 的问题：API 知识大量涌入 → 代码 9%、工具 8%、英文 4.2%，又被稀释了。
v8.2 目标（总量 40 万）：
  biz/domain 30% · know 12% · code 15% · tool 12% · safety 7% · english 6% · verbose 1.5% · 其他 16.5%
做法：每组按目标条数取样；不足的用有放回补齐（上限 3 倍），超出的随机下采样。
"""
from __future__ import annotations

import collections
import json
import pathlib
import random

SRC = pathlib.Path("/root/autodl-tmp/sft/v8_1.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_2.jsonl")
TOTAL = 400_000

TARGET = {
    "biz": 0.30, "know": 0.12, "code": 0.15, "tool": 0.12,
    "safety": 0.07, "english": 0.06, "verbose": 0.015, "other": 0.165,
}


def group_of(tag: str) -> str:
    t = tag or ""
    if t == "biz" or t.startswith("api_"):
        return "biz"
    if t == "know":
        return "know"
    if t.startswith("code"):
        return "code"
    if t.startswith("tool"):
        return "tool"
    if t in ("eq_safety", "danger_refuse2", "refusal"):
        return "safety"
    if t.startswith("english"):
        return "english"
    if t == "verbose":
        return "verbose"
    return "other"


def main() -> None:
    buckets = collections.defaultdict(list)
    with SRC.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            buckets[group_of(r.get("tag") or "")].append(r)
    for k, v in sorted(buckets.items()):
        print(f"  可用 {k:<9}{len(v):>8,}")

    rnd = random.Random(20261121)
    out = []
    for g, share in TARGET.items():
        pool = buckets.get(g, [])
        if not pool:
            print("缺组", g)
            continue
        need = int(TOTAL * share)
        if need <= len(pool):
            out += rnd.sample(pool, need)
            print(f"{g:<9} 采样 {need:>7,} / {len(pool):,}")
        else:
            times = min(3, -(-need // len(pool)))
            big = pool * times
            out += rnd.sample(big, need)
            print(f"{g:<9} 补齐 {need:>7,} / {len(pool):,}（×{need/len(pool):.2f}）")

    rnd.shuffle(out)
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    cnt = collections.Counter(group_of(r.get("tag") or "") for r in out)
    print(f"\n输出 {len(out):,} 行 → {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")
    for k, v in cnt.most_common():
        print(f"  {k:<9}{v:>8,}  {v/len(out)*100:5.1f}%")


if __name__ == "__main__":
    main()
