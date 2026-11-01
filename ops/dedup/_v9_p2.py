"""v9 p2: 28 路（文档级去重要用的）全局哈希多重集。

对 28 个分片的 1/64 内容定址指纹求「每个哈希出现在哪几个分片」：
  * MULTI = 出现在 >=2 个分片里的哈希（sorted uint64） -> 后面判「被其他分片覆盖」就查它
  * cov_union[s] = 分片 s 里被其他 27 个分片覆盖的哈希数
  * mult_hist[m] = 恰好出现在 m 个分片里的哈希个数
  * pair_sum = sum_{s<t} |S_s ∩ S_t| = sum_h C(m_h,2)   （与 p3 的 378 对逐一求和交叉验证）

内存安全：按哈希最高 6 位分 64 桶，每桶 ~68 万个值，逐桶 unique；绝不 concat 28 路。
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L

FP = "/root/autodl-tmp/_v9work/fp"
OUT = "/root/autodl-tmp/_v9work"
st = json.load(open(os.path.join(FP, "p1_stats28.json")))
SHARDS = sorted(st)
NS = len(SHARDS)
assert NS == 28, NS

arrs = [np.load(os.path.join(FP, "u_" + n + ".npy"), mmap_mode="r") for n in SHARDS]
tot_uniq = [int(a.size) for a in arrs]
print("mapped 28 arrays, uniq total=%d  (%.0f MB)"
      % (sum(tot_uniq), sum(a.nbytes for a in arrs) / 1e6), flush=True)

BITS = 6
NB = 1 << BITS
SHIFT = 64 - BITS
cov = np.zeros(NS, np.int64)
hist = np.zeros(NS + 1, np.int64)
pair_sum = 0
multi_parts = []
n_distinct_union = 0
t0 = time.time()
for k in range(NB):
    ch, ci = [], []
    for i, a in enumerate(arrs):
        i0 = int(np.searchsorted(a, np.uint64(k << SHIFT)))
        i1 = int(a.size) if k == NB - 1 else int(np.searchsorted(a, np.uint64((k + 1) << SHIFT)))
        if i1 > i0:
            ch.append(np.asarray(a[i0:i1]))
            ci.append(np.full(i1 - i0, i, np.uint8))
    if not ch:
        print("bucket %02d empty" % k, flush=True)
        continue
    H = np.concatenate(ch)
    S = np.concatenate(ci)
    del ch, ci
    order = np.argsort(H, kind="stable")
    Hs = H[order]
    Ss = S[order]
    del H, S, order
    newg = np.empty(Hs.size, bool)
    newg[0] = True
    np.not_equal(Hs[1:], Hs[:-1], out=newg[1:])
    starts = np.flatnonzero(newg)
    sizes = np.diff(np.append(starts, Hs.size))
    n_distinct_union += int(sizes.size)
    gs = np.repeat(sizes, sizes)
    mm = gs >= 2
    cov += np.bincount(Ss[mm], minlength=NS).astype(np.int64)
    sm = sizes[sizes >= 2]
    hist += np.bincount(sm, minlength=NS + 1)
    pair_sum += int((sm.astype(np.int64) * (sm - 1) // 2).sum())
    multi_parts.append(Hs[starts[sizes >= 2]].copy())
    print("bucket %02d n=%8d distinct=%7d multi=%7d cov=%d  %.0fs"
          % (k, Hs.size, sizes.size, int(sm.size), int(mm.sum()), time.time() - t0), flush=True)
    del Hs, Ss, newg, starts, sizes, gs, mm, sm

MULTI = np.concatenate(multi_parts) if multi_parts else np.empty(0, np.uint64)
del multi_parts
# 桶按高 6 位递增、桶内递增 -> 全数组已全局有序
assert MULTI.size == 0 or bool(np.all(MULTI[1:] > MULTI[:-1])), "MULTI not globally sorted"
np.save(os.path.join(OUT, "multi.npy"), MULTI)

res = dict(
    shards=SHARDS, n_shards=NS,
    uniq_per_shard={n: int(u) for n, u in zip(SHARDS, tot_uniq)},
    uniq_total=int(sum(tot_uniq)),
    distinct_union=int(n_distinct_union),
    multi=int(MULTI.size),
    cov_union_per_shard={n: int(c) for n, c in zip(SHARDS, cov)},
    cov_ratio_per_shard={n: float(c) / max(1, u) for n, c, u in zip(SHARDS, cov, tot_uniq)},
    mult_hist={int(m): int(hist[m]) for m in range(1, NS + 1)},
    pair_sum=int(pair_sum),
    duplicate_factor=float(pair_sum) / max(1, int(MULTI.size)),
    total_seconds=round(time.time() - t0, 1),
)
json.dump(res, open(os.path.join(OUT, "p2_multi.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("uniq_per_shard", "cov_union_per_shard",
                                                            "cov_ratio_per_shard")}, indent=1), flush=True)
print("cov_ratio per shard: min=%.4f max=%.4f mean=%.4f"
      % (min(res["cov_ratio_per_shard"].values()), max(res["cov_ratio_per_shard"].values()),
         float(np.mean(list(res["cov_ratio_per_shard"].values())))), flush=True)
print("DONE %.0fs" % (time.time() - t0), flush=True)
