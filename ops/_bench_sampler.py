# -*- coding: utf-8 -*-
"""测「数据管道」本身的吞吐：只跑采样器，不碰 GPU、不启动训练（2026-11-15 04:00）

如果采样器能稳定吐出 > 40k token/s，那 14k 的 tok/s 就不是数据供给问题。
"""
from __future__ import annotations

import json
import os
import pathlib
import statistics
import sys
import time

sys.path.insert(0, "<HOME>/repo")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")


def main() -> int:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "t1b", "<HOME>/repo/ops/train/_train_1b_v2.py")
    #: 只借它的 BUCKETS/QUOTA 常量，不跑 main
    src = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py").read_text(encoding="utf-8")
    ns: dict = {}
    start = src.index("BUCKETS: dict[str, list[str]] = {")
    end = src.index("\n}", start) + 2
    exec(src[start:end], ns)  # noqa: S102
    BUCKETS = ns["BUCKETS"]

    quota = json.loads(pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
                       .read_text(encoding="utf-8"))["by_bucket"]
    print(f"配额 {len(quota)} 桶 · {sum(quota.values())/1e9:.3f}B")
    print(f"BUCKETS {len(BUCKETS)} 桶")

    from ops.corpus._masked_sampler import MaskedBlockSampler  # noqa: PLC0415

    try:
        sampler = MaskedBlockSampler(quota, BUCKETS, seed=1234)
    except TypeError:
        sampler = MaskedBlockSampler(quota, BUCKETS)

    need = 24_576
    #: 预热
    sampler.next_tokens(need)
    N = 200
    lat = []
    t0 = time.time()
    for _ in range(N):
        t1 = time.time()
        sampler.next_tokens(need)
        lat.append(time.time() - t1)
    dt = time.time() - t0
    tps = N * need / dt
    lat.sort()
    print(f"\n采样 {N} 次 × {need:,} token · 用时 {dt:.2f}s")
    print(f"  → {tps:,.0f} token/s（数据管道上限）")
    print(f"  → 每次 {dt/N*1000:.1f} ms · 中位 {lat[N//2]*1000:.1f} ms · "
          f"p95 {lat[int(N*0.95)]*1000:.1f} ms · 最慢 {lat[-1]*1000:.1f} ms")
    print(f"\n对比：训练实际 14,059 tok/s → 若管道能到 {tps:,.0f}，瓶颈不在数据侧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
