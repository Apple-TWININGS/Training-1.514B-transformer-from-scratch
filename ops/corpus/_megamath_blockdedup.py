# -*- coding: utf-8 -*-
"""megamath 块内长重复过滤：删除局部重复的**后续副本**，保留首次出现。

为什么这么设计：
  实测 megamath 块间近重复 0%（语料是多样的），问题在**块内**——
  单块内最长连续逐字重复 p90=260 / 最大 1010 token。所以不能删文档，只能删重复跨度。
  删除"后续副本"而不是整块，避免误删正常公式（公式重述保留首次）。

性能设计（v2，实测从 260s/片降到目标 <60s/片）：
  · 哈希窗口 = 最短删除跨度 64 token；先把 4 个 token 打包成 1 个 uint64 字，
    于是只需对 16 个"字窗口"做滚动（原来是 64 次全量遍历）
  · 候选判定全向量化：argsort 后取相邻等哈希对 → 按距离过滤 → 一次性批量比对 64 token
  · 只有**真正确认**的重复对才进 Python 循环算延伸长度（约万级）

用法：
  python _megamath_blockdedup.py --limit 1 --dry      # 单片标定
  python _megamath_blockdedup.py --parts 12 --part 0  # 多进程分片
"""
import argparse
import pathlib
import time

import numpy as np

SRC = pathlib.Path("/root/autodl-tmp/corpus-v21/megamath")
DST = pathlib.Path("/root/autodl-tmp/corpus-v21/megamath_f")
K = 64          #: 哈希窗口 = 最短删除跨度（token）
W = 4           #: 每 4 个 token 打包成 1 个 uint64 字
KW = K // W     #: 16 个字窗口
MUL = np.uint64(1099511628211)


def rolling_hash(a: np.ndarray):
    """返回 (h, 位置单位)。h[i] 对应 token 位置 i*W 起的 K 个 token。"""
    m = len(a) // W
    if m < KW:
        return np.zeros(0, dtype=np.uint64)
    w = a[:m * W].reshape(m, W).astype(np.uint64)
    packed = (w[:, 0] | (w[:, 1] << 16) | (w[:, 2] << 32) | (w[:, 3] << 48)).ravel()
    n = m - KW + 1
    h = np.zeros(n, dtype=np.uint64)
    for j in range(KW):
        h *= MUL
        h += packed[j:j + n]
    return h


def plan_deletions(a: np.ndarray, local: int, min_len: int = K):
    """返回要删除的 (start, end) 列表 + 统计。删除"后面那次"。"""
    h = rolling_hash(a)
    if len(h) == 0:
        return [], 0, 0
    order = np.argsort(h, kind="stable")
    hs = h[order]
    ps = order.astype(np.int64) * W          #: 换成 token 位置

    same = hs[1:] == hs[:-1]
    gap = np.diff(ps)
    sel = same & (gap > 0) & (gap <= local)
    P, Q = ps[:-1][sel], ps[1:][sel]
    n_cand = int(len(P))
    if n_cand == 0:
        return [], 0, 0

    #: 批量比对 K 个 token
    idx = np.arange(K, dtype=np.int64)
    ok = (a[P[:, None] + idx] == a[Q[:, None] + idx]).all(axis=1)
    P, Q = P[ok], Q[ok]
    n_ver = int(len(P))
    if n_ver == 0:
        return [], n_cand, 0

    kills = []
    for p, q in zip(P.tolist(), Q.tolist()):
        p, q = int(p), int(q)
        L = K
        lim = min(q, len(a) - q)             #: 延伸不能越过 p..q 边界
        while L < lim and a[p + L] == a[q + L]:
            L += 1
        if L >= min_len:
            kills.append((q, min(q + L, len(a))))
    return kills, n_cand, n_ver


def merge(iv):
    if not iv:
        return []
    iv.sort()
    out = [list(iv[0])]
    for s, e in iv[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--local", type=int, default=4096)
    ap.add_argument("--min-len", type=int, default=K)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    shards = sorted(SRC.glob("*.bin"))
    print("分片 %d · 哈希窗口 %d token · 局部距离 ≤%d · part %d/%d"
          % (len(shards), K, a.local, a.part, a.parts))
    if a.parts > 1:
        shards = shards[a.part::a.parts]
        print("本进程负责 %d 片" % len(shards))
    if a.limit:
        shards = shards[:a.limit]
    if not a.dry:
        DST.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tot_in = tot_out = 0
    for i, sh in enumerate(shards):
        mm = np.memmap(sh, dtype=np.uint16, mode="r")
        n = len(mm)
        arr = np.asarray(mm)                 #: 全量读进内存（单片 ~100 MB）
        del mm
        kills, n_cand, n_ver = plan_deletions(arr, a.local, a.min_len)
        m = merge(kills)
        removed = sum(e - s for s, e in m)
        tot_in += n
        tot_out += n - removed
        if not a.dry:
            keep = np.ones(n, dtype=bool)
            for s, e in m:
                keep[s:e] = False
            arr[keep].tofile(DST / sh.name)
        del arr
        print("  [%2d/%d] %-30s %6.1fM tok · 候选 %7d · 确认 %6d · 区间 %5d · 删 %5.2f%% · %4.1fs"
              % (i + 1, len(shards), sh.name, n / 1e6, n_cand, n_ver, len(m),
                 100 * removed / max(1, n), time.time() - t0))
    pct = 100 * (tot_in - tot_out) / max(1, tot_in)
    print("\n合计：输入 %.3fB · 保留 %.3fB（删 %.2f%%）· 用时 %.0fs"
          % (tot_in / 1e9, tot_out / 1e9, pct, time.time() - t0))


if __name__ == "__main__":
    main()
