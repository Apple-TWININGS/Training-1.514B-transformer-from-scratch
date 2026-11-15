"""离线复现训练器的采样分布（2026-11-15 12:10）

与训练器完全一致的构造：quota(v21) + BUCKETS + profile_weights + val 排除。
不做快进（快进 66 万次太慢），只测「采样器的稳态分布」。
另外对「被饿死」的桶，检查它们的 profile 到底有多少可读量。
"""
import collections
import json
import pathlib
import sys

sys.path.insert(0, "/root/repo")

trainer = pathlib.Path("ops/train/_train_1b_v2.py").read_text(encoding="utf-8")


def grab(name: str, end: str = "\n}") -> dict:
    i = trainer.index(name)
    j = trainer.index(end, i) + len(end)
    ns = {}
    exec(trainer[i:j], ns)  # noqa: S102
    for k, v in ns.items():
        if isinstance(v, dict):
            return v
    raise SystemExit("no dict")


BUCKETS = grab("BUCKETS: dict[str, list[str]] = {")
quota = json.loads(pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
                   .read_text(encoding="utf-8"))["by_bucket"]

#: profile 权重（训练器用 masked_tokens）
pw = {}
wfile = pathlib.Path("/root/v21/v21_profile_weights.json")
if wfile.is_file():
    pw = json.loads(wfile.read_text(encoding="utf-8"))

#: 验证集排除
excl = {}
vf = pathlib.Path("/root/autodl-tmp/val/v21b/val_index_clean.json")
if not vf.is_file():
    vf = pathlib.Path("/root/autodl-tmp/val/v21b/val_index.json")
for r in json.loads(vf.read_text(encoding="utf-8")):
    excl.setdefault(str(r["shard"]), set()).add(int(r["off"]))

from ops.corpus._block_sampler import BlockSampler  # noqa: PLC0415

sampler = BlockSampler(quota, BUCKETS, seed=1234, profile_weights=pw, exclude=excl)
N, need = 3000, 12_288
c = collections.Counter()
for _ in range(N):
    sampler.next_tokens(need)
    c[sampler.last_bucket] += 1

tot_q = sum(quota.values())
print(f"=== 稳态分布（{N} 次采样）· dead profiles: {len(sampler._dead)} ===")
print(f"{'bucket':<18}{'probe':>8}{'quota':>8}")
for b in sorted(set(c) | set(quota), key=lambda x: -c.get(x, 0)):
    print(f"{b:<18}{c.get(b,0)/N*100:>7.1f}%{quota.get(b,0)/tot_q*100:>7.1f}%")

print("\n=== 被饿死桶的可读量 ===")
STARVED = ["wiki", "dl_wiki_zh", "ultrafine_zh", "judgement_zh", "stem_text",
           "books_zh", "novel", "annual_report", "cot_math", "instr_seed", "ind"]
for b in STARVED:
    for p in BUCKETS.get(b, []):
        bins = [x for x in (pathlib.Path("/root/autodl-tmp/corpus-v21") / p).glob("*.bin")
                if x.stat().st_size > 1 << 20]
        if not bins:
            continue
        shard = bins[0]
        try:
            starts, lengths = sampler._index_of(shard, p)
            avail = int(sum(lengths))
            print(f"  {b:<14}{p:<22}分片{len(bins):>3} 首片文档{len(starts):>6} "
                  f"可读token {avail/1e6:>8.1f}M")
        except Exception as exc:  # noqa: BLE001
            print(f"  {b:<14}{p:<22}❌ {type(exc).__name__}: {exc}")
