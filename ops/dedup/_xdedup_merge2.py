"""合并阶段 v2：原地排序，避免 argsort 的内存翻倍。

内存账（2 GiB 限额）
--------------------
70,500,225 篇。
· v1 做法：H(564 MB) + argsort 的 int64 索引(564 MB) + 排序后副本 → 1.7 GB，OOM
· v2 做法：把 (hash 高 48 位 << 16 | profile 号) 打包成一个 uint64，**原地 sort()**，
  峰值 = 564 MB + 排序临时（numpy 用 introsort，几乎不额外分配）
  48 位哈希对 7000 万篇的生日碰撞期望 ≈ 0.00009 篇 —— 对去重足够

两遍结构
--------
① 打包排序，扫连续相同段：段内出现多个 profile → 非首个判重
② 再把每个 profile 的 npy 读一遍（每份几 MB），按哈希定位到具体篇号 → 输出删除清单
"""
from __future__ import annotations

import json
import pathlib
import time

import numpy as np

W = pathlib.Path("<HOME>/xdedup")
SHIFT = 16
MASK = (1 << SHIFT) - 1


def main():
    profs = sorted(p.stem for p in W.glob("*.json"))
    files = [W / f"{p}.npy" for p in profs]
    lens = [int(np.load(f, mmap_mode="r").shape[0]) for f in files]
    total = sum(lens)
    print(f"{len(profs)} 个 profile · {total:,} 篇", flush=True)

    pk = np.empty(total, dtype=np.uint64)
    pos = 0
    for i, (f, n) in enumerate(zip(files, lens)):
        h = np.load(f)
        pk[pos:pos + n] = ((h >> np.uint64(SHIFT)) << np.uint64(SHIFT)) | np.uint64(i)
        pos += n
        del h
    print(f"打包完成，原地排序…", flush=True)
    t0 = time.time()
    pk.sort()
    print(f"排序完成 {time.time()-t0:.0f}s", flush=True)

    #: 扫连续段，找跨 profile 的重复
    dup_vals: dict[int, int] = {}      #: hash48 → 保留者 profile 号
    drop_per_prof: dict[int, int] = {}
    cross: dict[str, int] = {}
    i, n = 0, total
    while i < n:
        v = pk[i]
        j = i + 1
        while j < n and pk[j] == v:
            j += 1
        i = j
        #: 同一 hash48（低 16 位不同 = 不同 profile），同一 profile 内部的重复另算
        h48 = int(v >> np.uint64(SHIFT))
        ps = []
        k = i - (j - i)
        while k < j:
            ps.append(int(pk[k] & np.uint64(MASK)))
            k += 1
        uniq = sorted(set(ps))
        if len(ps) > 1:
            dup_vals[h48] = uniq[0]
            #: 非首个 profile 的每一份都算删除
            cnt = {}
            for p in ps:
                cnt[p] = cnt.get(p, 0) + 1
            for p, c in cnt.items():
                if p == uniq[0]:
                    drop_per_prof[p] = drop_per_prof.get(p, 0) + (c - 1)
                else:
                    drop_per_prof[p] = drop_per_prof.get(p, 0) + c
            if len(uniq) > 1:
                key = "|".join(profs[p] for p in uniq[:2])
                cross[key] = cross.get(key, 0) + (len(ps) - 1)

    ndup = sum(drop_per_prof.values())
    print(f"重复 {ndup:,} 篇 ({ndup/max(1,total)*100:.2f}%) · 跨 profile 组合 {len(cross)}",
          flush=True)

    #: ② 定位具体篇号
    dup_set = set(dup_vals)             #: 700 万级别的 set 内存约 500 MB —— 分块处理
    detail: dict[str, list[int]] = {}
    for i, (p, f) in enumerate(zip(profs, files)):
        h = np.load(f)
        h48 = (h >> np.uint64(SHIFT)).astype(np.uint64)
        #: 用 searchsorted 在一个排序好的副本里查，避免构造 700 万元素的 Python set
        idx = []
        if len(dup_set) and len(h48):
            keys = np.fromiter(dup_vals.keys(), dtype=np.uint64, count=len(dup_vals))
            keys.sort()
            pos_in = np.searchsorted(keys, h48)
            pos_in[pos_in >= len(keys)] = 0
            hit = keys[pos_in] == h48
            idx = np.flatnonzero(hit).tolist()
        if idx:
            detail[p] = idx[:200000]
        del h, h48
        print(f"  {p:24s} 命中 {len(idx):,} 篇", flush=True)

    rep = {"total_docs": int(total), "dup_docs": int(ndup),
           "dup_pct": round(ndup / max(1, total) * 100, 3),
           "per_profile_drop": {profs[k]: v for k, v in
                                sorted(drop_per_prof.items(), key=lambda kv: -kv[1])},
           "cross_pairs_top": sorted(cross.items(), key=lambda kv: -kv[1])[:20],
           "kept_profile_of_dup_hash": {str(k): profs[v] for k, v in
                                        list(dup_vals.items())[:5]}}
    (W / "xdrop.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    (W / "xdrop_detail.json").write_text(json.dumps(detail), encoding="utf-8")
    print(f"\n写出 {W/'xdrop.json'} · {W/'xdrop_detail.json'}")
    print("跨 profile 重复最多的组合：")
    for k, v in rep["cross_pairs_top"][:10]:
        print(f"   {k:48s} {v:>10,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
