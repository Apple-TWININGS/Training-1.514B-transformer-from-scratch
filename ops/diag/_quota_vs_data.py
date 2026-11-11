# -*- coding: utf-8 -*-
"""配额 vs 实际可用数据：找出「权重远大于数据量」的桶（会被反复重复）。

token 数 ≈ 分片字节数 / 2（uint16）。目录按 BUCKETS 的 profile 映射解析，
并跟随软链（corpus-v21 里很多是 symlink）。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, "/root/repo")
from ops.train._train_1b_v2 import BUCKETS            # noqa: E402

NEW = "/root/autodl-tmp/corpus-v21"
OLD = "/root/autodl-tmp/corpus-v20"
QUOTA = "/root/v21/v21_quota_ACTIVE.json"


def dir_tokens(path):
    tot = 0
    if not os.path.isdir(path):
        return 0
    for f in os.listdir(path):
        if not f.endswith(".bin"):
            continue
        p = os.path.join(path, f)
        try:
            sz = os.path.getsize(p)          #: 软链会跟到真实文件
        except OSError:
            continue
        tot += sz // 2
    return tot


def main():
    q = json.load(open(QUOTA, encoding="utf-8"))["by_bucket"]
    rows = []
    for b, w in sorted(q.items(), key=lambda kv: -kv[1]):
        profs = BUCKETS.get(b, [b])
        avail = 0
        used = []
        for pr in profs:
            t = dir_tokens(os.path.join(NEW, pr)) or dir_tokens(os.path.join(OLD, pr))
            if t:
                used.append(pr)
            avail += t
        rep = w / avail if avail else float("inf")
        rows.append((b, w, avail, rep, ",".join(used) or "—"))
    print(f"{'桶':<16}{'配额B':>8}{'可用B':>8}{'重复轮次':>9}  profile")
    for b, w, a, r, u in rows:
        flag = " ⚠️" if r > 3 else ""
        print(f"{b:<16}{w/1e9:>8.3f}{a/1e9:>8.3f}{r:>9.1f}{flag}  {u}")
    tot_w = sum(r[1] for r in rows)
    tot_a = sum(r[2] for r in rows)
    print(f"\n合计 配额 {tot_w/1e9:.2f}B · 可用 {tot_a/1e9:.2f}B · 平均重复 {tot_w/max(1,tot_a):.2f} 轮")
    over = [r for r in rows if r[3] > 3]
    if over:
        print("\n重复超过 3 轮的桶（建议降权或补数据）：")
        for b, w, a, r, u in over:
            print(f"  {b:<16} 配额 {w/1e9:.3f}B / 可用 {a/1e9:.3f}B = {r:.1f} 轮")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
