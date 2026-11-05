# -*- coding: utf-8 -*-
"""数据侧复读体检：测「喂进去的 token 流本身有多重复」。

这是复读的**上游指标**——模型只能学到数据里有的东西。
零风险：只读分片，不碰 GPU、不碰训练进程。

指标
----
rep_k     = 1 - 不同 k-gram 数 / k-gram 总数（越高越重复）
坏窗%      = rep3 > 10% 的窗口占比
最长周期 k = 窗口内最长的「token[i] == token[i-k]」连续长度（k=3）
"""
import ast
import pathlib
import random

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
SRC = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
WIN, NB, SEED = 4096, 60, 20261106

BUCKETS = None
for n in ast.parse(SRC.read_text(encoding="utf-8")).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break
PROFS = []
for b, ps in BUCKETS.items():
    for p in ps:
        PROFS.append((b, p))


def shards_of(p):
    for root in (NEW, V20):
        d = root / p
        if d.is_dir():
            ss = [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
            if ss:
                return ss, root.name
    return [], "?"


def rep_k(a, k):
    n = len(a) - k + 1
    if n <= 1:
        return 0.0
    v = sliding_window_view(a, k)
    uniq = np.unique(v, axis=0).shape[0]
    return 1.0 - uniq / n


def longest_periodic(a, k):
    if len(a) <= k:
        return 0
    eq = (a[k:] == a[:-k])
    best = run = 0
    for e in eq:
        run = run + 1 if e else 0
        if run > best:
            best = run
    return best + 1 if best else 0


print("窗口 %d token · 每 profile 抽 %d 窗 · 桶内全部 profile\n" % (WIN, NB))
print("  %-14s %-18s %7s %7s %7s %9s %8s"
      % ("bucket", "profile", "rep2", "rep3", "rep4", "最长周期3", "坏窗>10%"))
rows = []
cur = None
for bucket, p in PROFS:
    ss, root = shards_of(p)
    if not ss:
        continue
    rng = random.Random(SEED)
    acc2 = acc3 = acc4 = 0.0
    worst = 0
    bad = n_ok = 0
    for _ in range(NB):
        sh = rng.choice(ss)
        n = sh.stat().st_size // 2
        if n <= WIN + 2:
            continue
        off = rng.randrange(0, n - WIN - 1)
        mm = np.memmap(sh, dtype=np.uint16, mode="r")
        a = np.asarray(mm[off:off + WIN], dtype=np.int64)
        del mm
        a = a[a != 0]
        if len(a) < 256:
            continue
        x2, x3, x4 = rep_k(a, 2), rep_k(a, 3), rep_k(a, 4)
        acc2 += x2
        acc3 += x3
        acc4 += x4
        worst = max(worst, longest_periodic(a, 3))
        bad += int(x3 > 0.10)
        n_ok += 1
    if not n_ok:
        continue
    if bucket != cur:
        print()
        cur = bucket
    rows.append((acc3 / n_ok, bucket, p, acc2 / n_ok, acc4 / n_ok, worst,
                 100 * bad / n_ok))
    print("  %-14s %-18s %6.2f%% %6.2f%% %6.2f%% %9d %7.1f%%"
          % (bucket, p, 100 * acc2 / n_ok, 100 * acc3 / n_ok, 100 * acc4 / n_ok,
             worst, 100 * bad / n_ok))

rows.sort(reverse=True)
print("\n=== 按 rep3 排序 ===")
for x3, bucket, p, x2, x4, run, bad in rows:
    flag = "  🔴" if x3 > 0.10 else ("  🟡" if x3 > 0.05 else "  ✅")
    print("  %-18s %-14s rep3 %6.2f%% · 坏窗 %5.1f%% · 最长周期3 %d%s"
          % (p, bucket, 100 * x3, bad, run, flag))
