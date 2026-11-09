# -*- coding: utf-8 -*-
"""块内去重的召回回归测试（审核用，不参与训练管线）。

背景：`ops/corpus/_megamath_blockdedup.py` 的哈希只在 **4 对齐** 的 64-gram 起点建表
（`packed` 把 4 个 token 打包成 1 个 uint64 字，`ps = order * W`）。于是只有当重复跨度
L 满足 `L % 4 == 0` 时，两份副本才会同时落在表里 —— 否则一个都匹配不上。

本脚本用合成数据把这件事量化，并给出修复版（前缀和滚动哈希，覆盖全部起始位置）的对照。

用法：
  python ops/eval/_dedup_recall_test.py          # 打印对照 + 断言
  python ops/eval/_dedup_recall_test.py --quick  # 跳过随机注入那一项
退出码 0 = 修复版达标；1 = 有问题。
"""
import argparse
import importlib.util
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from console_utf8 import enable_utf8_output  # noqa: E402

CUR = HERE.parent / "corpus" / "_megamath_blockdedup.py"
K = 64
B = np.uint64(0x9E3779B97F4A7C15)
M = 1 << 64


def load_current():
    spec = importlib.util.spec_from_file_location("_dd", CUR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── 修复版：多项式滚动哈希 + 前缀和，O(1)/位置，覆盖所有起点 ──────────────
def hashes_all(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.uint64)
    n = len(a)
    if n < K:
        return np.zeros(0, dtype=np.uint64)
    Binv = np.uint64(pow(int(B), -1, M))
    one = np.uint64(1)
    bp = np.cumprod(np.full(n, B, dtype=np.uint64))       # B^k（uint64 回绕 = mod 2^64，符合预期）
    bp = np.concatenate(([one], bp[:-1]))                 # B^0..B^(n-1)
    binvp = np.cumprod(np.full(n, Binv, dtype=np.uint64))
    binvp = np.concatenate(([one], binvp[:-1]))
    w = a * binvp
    s = np.zeros(n + 1, dtype=np.uint64)
    np.cumsum(w, out=s[1:])
    t = np.arange(n - K + 1)
    return (s[K:] - s[:-K]) * bp[t + K - 1]


def plan_all(a, local, min_len=K) -> list:
    a = np.asarray(a, dtype=np.int64)
    h = hashes_all(a)
    if len(h) == 0:
        return []
    order = np.argsort(h, kind="stable")
    hs, ps = h[order], order.astype(np.int64)
    same = hs[1:] == hs[:-1]
    gap = np.diff(ps)
    sel = same & (gap > 0) & (gap <= local)
    P, Q = ps[:-1][sel], ps[1:][sel]
    if not len(P):
        return []
    idx = np.arange(K, dtype=np.int64)
    ok = (a[P[:, None] + idx] == a[Q[:, None] + idx]).all(axis=1)
    P, Q = P[ok], Q[ok]
    kills = []
    for p, q in zip(P.tolist(), Q.tolist()):
        p, q = int(p), int(q)
        L = K
        lim = min(q, len(a) - q)
        while L < lim and a[p + L] == a[q + L]:
            L += 1
        if L >= min_len:
            kills.append((q, min(q + L, len(a))))
    return kills


def removed_of(kills, merge) -> int:
    return sum(e - s for s, e in merge(kills))


def mk(offset: int, rep: int, n: int = 2048, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.integers(10, 60000, size=n).astype(np.int64)
    a[offset + rep:offset + 2 * rep] = a[offset:offset + rep]
    return a


def main() -> int:
    enable_utf8_output()
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dd = load_current()
    bad = 0

    print("① 单个重复跨度的删除量（真值 = 跨度长度 L）")
    print("   %-9s %-26s %s" % ("L", "现版 off0..3", "修复版 off0..3"))
    for rep in (300, 301, 302, 303, 500):
        cur = [removed_of(dd.plan_deletions(mk(o, rep), 4096, 64)[0], dd.merge) for o in range(4)]
        fix = [removed_of(plan_all(mk(o, rep), 4096, 64), dd.merge) for o in range(4)]
        ok = all(x == rep for x in fix)          # 只要求修复版删满；现版应失败
        bad += 0 if ok else 1
        print("   %-9d %-26s %-26s %s" % (rep, cur, fix, "" if ok else "✗"))
    print("   => 现版只处理 L%4==0；L%4!=0 时删除量为 0\n")

    if not a.quick:
        print("② 随机注入重复后的召回率（真值 = 注入 token 数）")
        rng = np.random.default_rng(0)
        n = 200_000
        arr = rng.integers(10, 60000, size=n).astype(np.int64).tolist()
        chunks, pos = [], 0
        while pos < n - 2000:
            L = int(rng.integers(64, 900))
            chunks.append((pos, L))
            pos += L + int(rng.integers(200, 2000))
        ins = dup = 0
        for p, L in chunks:
            src = arr[p + ins:p + ins + L]
            at = int(rng.integers(len(arr) - L - 1))
            arr[at:at] = src
            dup += L
            ins += L
        arr = np.array(arr, dtype=np.int64)
        t0 = time.time()
        cur = removed_of(dd.plan_deletions(arr, 10 ** 9, 64)[0], dd.merge)
        t1 = time.time()
        fix = removed_of(plan_all(arr, 10 ** 9, 64), dd.merge)
        t2 = time.time()
        print("   注入 %d token（%.1f%% of %d）" %
              (dup, 100 * dup / len(arr), len(arr)))
        print("   现版   删除 %6d → 召回 %5.1f%%（%.1fs）" % (cur, 100 * cur / dup, t1 - t0))
        print("   修复版 删除 %6d → 召回 %5.1f%%（%.1fs）" % (fix, 100 * fix / dup, t2 - t1))
        if fix < 0.95 * dup:
            print("   ✗ 修复版召回不足 95%")
            bad += 1
        else:
            print("   ✓ 修复版达标\n")

    print("结论：修复版在 4 种偏移下都能删满整段跨度；现版只在 L%4==0 时有效。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
