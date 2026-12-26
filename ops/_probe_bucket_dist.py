"""直接测采样器的桶分布 vs 配额（2026-11-15 12:05）

用 BlockSampler（训练器实际用的那个），不训练、不占 GPU。
"""
import collections
import json
import pathlib
import sys

sys.path.insert(0, "<HOME>/repo")

src = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py").read_text(encoding="utf-8")
ns = {}
i = src.index("BUCKETS: dict[str, list[str]] = {")
j = src.index("\n}", i) + 2
exec(src[i:j], ns)  # noqa: S102
BUCKETS = ns["BUCKETS"]

quota = json.loads(pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
                   .read_text(encoding="utf-8"))["by_bucket"]
from ops.corpus._block_sampler import BlockSampler  # noqa: PLC0415

sampler = BlockSampler(quota, BUCKETS, seed=1234)
N, need = 20000, 12_288
c = collections.Counter()
for _ in range(N):
    sampler.next_tokens(need)
    c[sampler.last_bucket] += 1

tot_q = sum(quota.values())
print(f"{'bucket':<18}{'observed':>10}{'quota':>8}{'diff':>8}")
bad = 0
for b in sorted(set(c) | set(quota), key=lambda x: -c.get(x, 0)):
    obs = c.get(b, 0) / N * 100
    q = quota.get(b, 0) / tot_q * 100
    flag = ""
    if abs(obs - q) > max(2.0, q * 0.35):
        flag = "  ⚠️"
        bad += 1
    print(f"{b:<18}{obs:>9.1f}%{q:>7.1f}%{obs - q:>+7.1f}{flag}")
print(f"\n偏离超过阈值的桶: {bad}")
