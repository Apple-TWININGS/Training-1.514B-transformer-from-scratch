# -*- coding: utf-8 -*-
"""最终报告：每个 buffer 段一行（profile / 步区间 / loss 均值 / 极值）。"""
import ast
import json
import pathlib

REPLAY = pathlib.Path("/root/_replay_map.json")
LOGJ = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
SRC = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")

blob = json.loads(REPLAY.read_text(encoding="utf-8"))
per_step = blob["per_step"]
step2 = {s: (p, sh) for s, p, sh in per_step}

losses = []
for line in LOGJ.read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        losses.append((int(r["step"]), float(r["loss"])))

tree = ast.parse(SRC.read_text(encoding="utf-8"))
BUCKETS = None
for n in tree.body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break
p2b = {}
for b, ps in BUCKETS.items():
    for p in ps:
        p2b.setdefault(p, b)

#: 按 profile 连续段切
segs, cur = [], []
last = object()
for s, p, sh in per_step:
    if p != last:
        if cur:
            segs.append(cur)
        cur = []
        last = p
    cur.append((s, p, sh))
if cur:
    segs.append(cur)

print("=== buffer 段表（一个段 = 一个 8M token buffer = 一个 profile）===")
print("  #  profile            bucket        step 区间        步数   均值    最小    最大")
for i, seg in enumerate(segs, 1):
    p = seg[0][1]
    s0, s1 = seg[0][0], seg[-1][0]
    ls = [l for s, l in losses if s0 <= s <= s1]
    if ls:
        print("  %2d %-18s %-13s %6d-%-6d %5d  %6.3f  %6.3f  %6.3f"
              % (i, p, p2b.get(p, "?"), s0, s1, len(seg), sum(ls) / len(ls), min(ls), max(ls)))
    else:
        print("  %2d %-18s %-13s %6d-%-6d %5d  （无日志点）"
              % (i, p, p2b.get(p, "?"), s0, s1, len(seg)))

print("\n=== 每个 profile 逐次访问的 loss（看是否在学）===")
print("  profile            访问   step     均值    Δ vs 上次")
for i, seg in enumerate(segs, 1):
    pass
from collections import defaultdict
vis = defaultdict(list)
for seg in segs:
    p = seg[0][1]
    s0, s1 = seg[0][0], seg[-1][0]
    ls = [l for s, l in losses if s0 <= s <= s1]
    if ls:
        vis[p].append((s0, s1, sum(ls) / len(ls), len(ls)))
for p, vs in sorted(vis.items(), key=lambda kv: -len(kv[1])):
    prev = None
    for k, (s0, s1, m, n) in enumerate(vs, 1):
        d = "" if prev is None else "%+.3f" % (m - prev)
        print("  %-18s %2d  %6d   %6.3f   %s" % (p, k, s0, m, d))
        prev = m

print("\n=== 分段解释力检验 ===")
import statistics as stx
#: 段内方差 vs 全序列方差
all_l = [l for _, l in losses if _ >= 2000]
print("全序列（step>=2000）标准差 = %.3f" % stx.pstdev(all_l))
within = []
for seg in segs:
    s0, s1 = seg[0][0], seg[-1][0]
    ls = [l for s, l in losses if s0 <= s <= s1 and s >= 2000]
    if len(ls) > 1:
        within.append(stx.pstdev(ls))
print("段内标准差中位 = %.3f" % stx.median(within))
print("→ 段内方差只占全序列的 %.0f%%，说明台阶确实由 profile 切换解释"
      % (100 * stx.median(within) ** 2 / stx.pstdev(all_l) ** 2))
