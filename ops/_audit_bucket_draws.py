"""离线审计：采样器「换桶」分布 vs 配额（2026-11-15 13:05）

背景：采样器不是每步换桶，而是**每重填一次 16M token 的 buffer 才换一次桶**
（每 buffer ≈ 163 步）。所以按 batch 统计会看到"600/600 全是同一个桶"，
那不是 bug，是 buffer 粒度的必然结果。

本脚本只数「换桶次数」（= buffer 重填次数），跑够 60 次换桶就停，
把「每个桶被抽中的次数」与配额占比对比。纯 CPU、不占 GPU。
"""
import collections
import json
import pathlib
import sys
import time

sys.path.insert(0, "/root/repo")
trainer = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py").read_text(encoding="utf-8")
i = trainer.index("BUCKETS: dict[str, list[str]] = {")
j = trainer.index("\n}", i) + 2
ns = {}
exec(trainer[i:j], ns)  # noqa: S102
BUCKETS = ns["BUCKETS"]

quota = json.loads(pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
                   .read_text(encoding="utf-8"))["by_bucket"]

from ops.corpus._block_sampler import BlockSampler  # noqa: PLC0415

sampler = BlockSampler(quota, BUCKETS, seed=1234)
need = 12_288
TARGET_DRAWS = 60

draws = collections.Counter()
last = None
calls = 0
t0 = time.time()
while sum(draws.values()) < TARGET_DRAWS:
    sampler.next_tokens(need)
    calls += 1
    b = sampler.last_bucket
    if b != last:
        draws[b] += 1
        last = b

tot_q = sum(quota.values())
n = sum(draws.values())
print(f"换桶 {n} 次 · 共 {calls:,} 次 next_tokens · 每次换桶约 {calls/max(n,1):.0f} 次调用 "
      f"· 用时 {time.time()-t0:.0f}s")
print(f"{'bucket':<18}{'抽中':>6}{'期望':>8}{'比值':>7}")
bad = []
for b in sorted(quota, key=lambda x: -quota[x]):
    got = draws.get(b, 0)
    exp = quota[b] / tot_q * n
    ratio = got / exp if exp > 0 else 1.0
    flag = "  <<" if exp >= 3 and got == 0 else ""
    if exp >= 3 and got == 0:
        bad.append(b)
    print(f"{b:<18}{got:>6}{exp:>8.1f}{ratio:>7.2f}{flag}")
print("\n期望>=3 却一次没抽到:", bad or "无")
out = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/bucket_draws.json")
out.write_text(json.dumps({"draws": n, "counts": dict(draws)}, ensure_ascii=False, indent=1),
               encoding="utf-8")
print("已写", out)
