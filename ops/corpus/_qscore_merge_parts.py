#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把按分片切片跑出来的 `<out>/part_NNN/` 合并成一个 profile 的 keep/scores。

为什么需要
----------
002 只有 2 GiB cgroup，skypile 这种 4M+ 篇的 profile 一口气跑必被 SIGKILL。
所以改成「一个分片一个进程」，输出进 part_NNN；这里按序号顺序拼接，
保持「分片按文件名排序 → 分片内按 EOS 顺序」的全局篇序 —— 与训练端读片顺序一致。

产物（覆盖到父目录）
    <out>/keep.npy     bool，逐篇
    <out>/scores.npy   float32
    <out>/report.json  合并后的统计
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


def main() -> int:
    if len(sys.argv) < 2:
        print("用法: _qscore_merge_parts.py <out_dir>")
        return 2
    root = pathlib.Path(sys.argv[1])
    parts = sorted(p for p in root.glob("part_*") if p.is_dir())
    if not parts:
        print(f"{root} 下没有 part_* 目录")
        return 2

    keep, scores = [], []
    buckets = {"A": 0, "B": 0, "C": 0, "D": 0}
    docs = tok = 0
    for p in parts:
        kp, sc = p / "keep.npy", p / "scores.npy"
        if not kp.is_file() or not sc.is_file():
            print(f"  跳过 {p.name}（缺 npy）")
            continue
        k = np.load(kp)
        s = np.load(sc)
        keep.append(k)
        scores.append(s)
        docs += int(k.size)
        tok += int(s.size)   # 逐篇 token 数未存，用篇数代替报账
        rep = p / "report.json"
        if rep.is_file():
            r = json.loads(rep.read_text(encoding="utf-8"))
            for b in buckets:
                buckets[b] += r.get("buckets", {}).get(b, 0)
        print(f"  {p.name}: {k.size:,} 篇")

    K = np.concatenate(keep) if keep else np.zeros(0, bool)
    S = np.concatenate(scores) if scores else np.zeros(0, np.float32)
    np.save(root / "keep.npy", K)
    np.save(root / "scores.npy", S)
    (root / "report.json").write_text(json.dumps({
        "docs": int(K.size), "buckets": buckets,
        "kept_docs": int(K.sum()), "keep_frac": round(float(K.mean()) if K.size else 0, 4),
        "parts": [p.name for p in parts],
        "note": "由 _qscore_merge_parts.py 合并分片切片结果",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"合并 {len(parts)} 片 → {K.size:,} 篇 · 保留 {int(K.sum()):,} "
          f"({K.mean():.2%}) · 分档 {buckets}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
