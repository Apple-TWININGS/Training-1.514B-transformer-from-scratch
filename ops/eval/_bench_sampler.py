"""纯 CPU 测采样器能吐多快——判断 24k tok/s 到底是采样器卡住还是 GPU 卡住。

三个对照：
  A. 老 Sampler：连续字节随机偏移（就是"纯 DDP 天花板"用的那个）
  B. MaskedSampler：每步按篇切片
  C. BlockSampler：顺序 8M 块 + 已在训练里用

只跑 CPU，不占卡。若 C 明显低于 24k，说明 GPU 在等 CPU，天花板不是 29.6k 那个数。

    python _bench_sampler.py --steps 300
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

import numpy as np

sys.path.insert(0, "<HOME>/repo")
from ops.corpus._block_sampler import BlockSampler
from ops.corpus._masked_sampler import NEW, V20, MaskedSampler

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_30B_v3.json")
PROF = pathlib.Path("<HOME>/v21/v21_profiles_v2.json")
BUCKETS_FILE = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")
NEED = 6 * 2048


def load_buckets() -> dict:
    import ast
    src = BUCKETS_FILE.read_text(encoding="utf-8")
    start = src.index("BUCKETS: dict[str, list[str]] = ")
    return ast.literal_eval(ast.parse(src[start:]).body[0].value)


class RawSampler:
    """连续字节随机偏移：相当于不做掩码、不按篇切的老路径。"""

    def __init__(self, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.files = []
        for root in (V20, NEW):
            if root.is_dir():
                for d in root.iterdir():
                    if d.is_dir():
                        self.files += [b for b in d.glob("*.bin") if b.stat().st_size > 1 << 20]
        print(f"    RawSampler 可用分片 {len(self.files)}")

    def next_tokens(self, need: int) -> np.ndarray:
        f = self.files[self.rng.randrange(len(self.files))]
        n = f.stat().st_size // 2
        if n <= need + 1:
            off = 0
        else:
            off = self.rng.randrange(0, n - need - 1)
        with open(f, "rb") as fh:
            fh.seek(off * 2)
            return np.frombuffer(fh.read((need + 1) * 2), dtype=np.uint16)


def bench(name: str, sampler, steps: int) -> float:
    t0 = time.time()
    for _ in range(steps):
        arr = sampler.next_tokens(NEED)
        assert arr.size >= NEED, f"{name}: 返回 {arr.size} < {NEED}"
    dt = time.time() - t0
    rate = steps * NEED / dt
    print(f"  {name:16s} {rate:10,.0f} tok/s  ({dt/steps*1000:6.1f} ms/步)")
    return rate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()

    quota = json.loads(QUOTA.read_text())["by_bucket"]
    prof = json.loads(PROF.read_text())
    pw = {k: float(v.get("masked_tokens") or 1) for k, v in prof.items()}
    buckets = load_buckets()

    print(f"每次 {NEED:,} token · 每项跑 {a.steps} 步（纯 CPU）\n")
    print("A. 连续字节随机偏移（老路径）")
    raw = bench("RawSampler", RawSampler(1), a.steps)

    print("\nB. MaskedSampler（每步按篇切片）")
    ms = MaskedSampler(quota, buckets, seed=2, profile_weights=pw)
    masked = bench("MaskedSampler", ms, a.steps)

    print("\nC. BlockSampler（顺序 8M 块，训练里用的）")
    bs = BlockSampler(quota, buckets, seed=3, profile_weights=pw)
    block = bench("BlockSampler", bs, a.steps)

    print(f"\n训练实测 24,156 tok/s 相对：")
    for nm, r in (("Raw", raw), ("Masked", masked), ("Block", block)):
        print(f"  {nm:7s} 采样器上限 {r:9,.0f} → 训练跑到 24,156 相当于用了 {24156/r*100:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
