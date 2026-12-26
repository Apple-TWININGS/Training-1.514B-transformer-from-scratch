"""合并阶段：把各 profile 的篇哈希拼起来排序，找跨 profile 重复。

单文件独立运行（避免 heredoc 吞掉异常）。
"""
from __future__ import annotations

import json
import pathlib
import time
from collections import Counter

import numpy as np

W = pathlib.Path("<HOME>/xdedup")


def main():
    js = sorted(W.glob("*.json"))
    profs = [p.stem for p in js]
    print(f"可用 profile {len(profs)} 个", flush=True)
    if not profs:
        raise SystemExit("没有哈希文件")

    Hs, Ps = [], []
    for i, p in enumerate(profs):
        f = W / f"{p}.npy"
        if not f.is_file():
            print(f"  跳过 {p}（无 npy）", flush=True)
            continue
        h = np.load(f)
        Hs.append(h)
        Ps.append(np.full(len(h), i, dtype=np.int16))
    H = np.concatenate(Hs)
    P = np.concatenate(Ps)
    print(f"总计 {len(H):,} 篇 · 排序…", flush=True)

    t0 = time.time()
    order = np.argsort(H, kind="stable")
    Hs2, Ps2 = H[order], P[order]
    dup = np.zeros(len(Hs2), dtype=bool)
    dup[1:] = (Hs2[1:] == Hs2[:-1])
    print(f"重复 {int(dup.sum()):,} 篇 ({dup.sum()/max(1,len(Hs2))*100:.2f}%) · "
          f"{time.time()-t0:.0f}s", flush=True)

    #: 组级遍历，统计跨 profile 组合
    cross: dict[str, int] = {}
    i, n = 0, len(Hs2)
    while i < n:
        j = i + 1
        while j < n and Hs2[j] == Hs2[i]:
            j += 1
        if j - i > 1:
            ps = sorted({int(x) for x in Ps2[i:j]})
            if len(ps) > 1:
                key = "|".join(profs[x] for x in ps[:2])
                cross[key] = cross.get(key, 0) + (j - i - 1)
        i = j

    dup_g = order[dup]
    cnt = Counter(int(P[g]) for g in dup_g)
    rep = {
        "total_docs": int(n),
        "dup_docs": int(dup.sum()),
        "dup_pct": round(float(dup.sum()) / max(1, n) * 100, 3),
        "per_profile_drop": {profs[k]: int(v) for k, v in
                             sorted(cnt.items(), key=lambda kv: -kv[1])},
        "cross_pairs_top": sorted(cross.items(), key=lambda kv: -kv[1])[:20],
    }
    (W / "xdrop.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    np.save(W / "dup_global.npy", dup_g)
    print(f"\n写出 {W/'xdrop.json'}")
    print("跨 profile 重复最多的组合：")
    for k, v in rep["cross_pairs_top"][:10]:
        print(f"   {k:48s} {v:>10,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
