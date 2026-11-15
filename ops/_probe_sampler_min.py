"""最小复现：只给 quota + BUCKETS（不带 exclude/pw），看桶分布与单桶可读量"""
import collections
import json
import pathlib
import sys

sys.path.insert(0, "/root/repo")
trainer = pathlib.Path("ops/train/_train_1b_v2.py").read_text(encoding="utf-8")
i = trainer.index("BUCKETS: dict[str, list[str]] = {")
j = trainer.index("\n}", i) + 2
ns = {}
exec(trainer[i:j], ns)  # noqa: S102
BUCKETS = ns["BUCKETS"]
quota = json.loads(pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
                   .read_text(encoding="utf-8"))["by_bucket"]

from ops.corpus._block_sampler import BlockSampler  # noqa: PLC0415

sampler = BlockSampler(quota, BUCKETS, seed=1234)
N, need = 2000, 12_288
c = collections.Counter()
fails = 0
for _ in range(N):
    try:
        sampler.next_tokens(need)
        c[sampler.last_bucket] += 1
    except RuntimeError:
        fails += 1
        break

tot_q = sum(quota.values())
print(f"=== 2000 次采样 · 异常 {fails} · dead {len(sampler._dead)} ===")
for b in sorted(set(c) | set(quota), key=lambda x: -c.get(x, 0)):
    print(f"{b:<18}{c.get(b,0)/max(1,sum(c.values()))*100:>7.1f}%{(quota.get(b,0)/tot_q*100):>8.1f}%")

print("\n=== 单桶首片可读量 ===")
for b in ("wiki", "books_zh", "novel", "en_edu", "code"):
    for p in BUCKETS.get(b, [])[:2]:
        bins = [x for x in (pathlib.Path("/root/autodl-tmp/corpus-v21") / p).glob("*.bin")
                if x.stat().st_size > 1 << 20]
        if not bins:
            print(f"  {b:<12}{p:<18}无分片")
            continue
        starts, lengths = sampler._index_of(bins[0], p)
        print(f"  {b:<12}{p:<18}分片{len(bins):>3} 首片文档{len(starts):>6} "
              f"可读 {int(sum(lengths))/1e6:>8.1f}M token")
