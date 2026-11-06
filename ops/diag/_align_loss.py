# -*- coding: utf-8 -*-
"""把重放得到的「每步 profile」和日志 loss 对齐，出每 profile / 每桶的 loss。"""
import json
import pathlib
import statistics as st
from collections import defaultdict

REPLAY = pathlib.Path("/root/_replay_map.json")
LOGJ = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
BUCKETS_FROM = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
WARM = 2000

blob = json.loads(REPLAY.read_text(encoding="utf-8"))
per_step = blob["per_step"]                 # [[step, profile, shard], ...]
refills = blob["refills"]
step2prof = {s: p for s, p, _ in per_step}

losses = []
for line in LOGJ.read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        losses.append((int(r["step"]), float(r["loss"])))

#: profile → bucket
import ast
tree = ast.parse(BUCKETS_FROM.read_text(encoding="utf-8"))
BUCKETS = None
for node in tree.body:
    if isinstance(node, ast.AnnAssign):          #: BUCKETS: dict[...] = {...}
        if getattr(node.target, "id", "") == "BUCKETS":
            BUCKETS = ast.literal_eval(node.value)
            break
    elif isinstance(node, ast.Assign):
        if any(getattr(t, "id", "") == "BUCKETS" for t in node.targets):
            BUCKETS = ast.literal_eval(node.value)
            break
if BUCKETS is None:
    raise SystemExit("❌ 源码里找不到 BUCKETS")
prof2bucket = {}
for b, ps in BUCKETS.items():
    for p in ps:
        prof2bucket.setdefault(p, []).append(b)

print("=== 对齐率 ===")
hit = sum(1 for s, _ in losses if s in step2prof)
print("日志点 %d 个 · 能在重放里找到 profile 的 %d 个（%.1f%%）"
      % (len(losses), hit, 100 * hit / len(losses)))
missed = [s for s, _ in losses if s not in step2prof]
if missed:
    print("  对不上的 step：", missed[:10], "... 共", len(missed))

print("\n=== 换块处是否真的跳变（验证重放正确性）===")
lmap = dict(losses)
bounds = []
prev = None
for r in refills:
    #: 每块的第一段步号
    bounds.append(r)
starts = []
i = 0
last = None
for s, p, _ in per_step:
    if last is not None and p != last:
        starts.append(s)
    last = p
print("profile 切换点（共 %d 个）:" % len(starts), starts)

jump_on, jump_off = [], []
for i, (s, l) in enumerate(losses):
    if i == 0:
        continue
    prev_l = losses[i - 1][1]
    d = abs(l - prev_l)
    if any(abs(s - b) <= 60 for b in starts):
        jump_on.append(d)
    else:
        jump_off.append(d)
print("切换点附近 |Δloss| 中位 = %.2f（%d 个点）" % (st.median(jump_on), len(jump_on)))
print("非切换点   |Δloss| 中位 = %.2f（%d 个点）" % (st.median(jump_off), len(jump_off)))

#: 每 profile
print("\n=== 每个 profile 的 loss（step>=%d）===" % WARM)
by_p = defaultdict(list)
for s, l in losses:
    if s < WARM or s not in step2prof:
        continue
    by_p[step2prof[s]].append((s, l))
rows = []
for p, xs in by_p.items():
    v = [l for _, l in xs]
    b = "/".join(prof2bucket.get(p, ["?"]))
    rows.append((st.mean(v), p, b, len(v), st.median(v), st.pstdev(v) if len(v) > 1 else 0))
rows.sort(reverse=True)
print("  %-20s %-14s %5s %7s %7s %6s" % ("profile", "bucket", "n", "均值", "中位", "标准差"))
for mean, p, b, n, med, sd in rows:
    print("  %-20s %-14s %5d %7.3f %7.3f %6.3f" % (p, b, n, mean, med, sd))

#: 每桶
print("\n=== 每个桶的 loss（step>=%d，按步数加权）===" % WARM)
by_b = defaultdict(list)
for mean, p, b, n, med, sd in rows:
    for bb in prof2bucket.get(p, ["?"]):
        by_b[bb].append((mean, n))
print("  %-16s %6s %7s" % ("bucket", "步数", "加权均值"))
tot_n = sum(n for xs in by_b.values() for _, n in xs)
for b, xs in sorted(by_b.items(), key=lambda kv: -sum(n for _, n in kv[1])):
    n = sum(x for _, x in xs)
    w = sum(m * x for m, x in xs) / n
    print("  %-16s %6d %7.3f   (%.1f%%)" % (b, n, w, 100 * n / tot_n))

#: 同一 profile 反复出现时，第一次 vs 最后一次
print("\n=== 同一个 profile 的多次访问：第一次 vs 最后一次 ===")
visits = defaultdict(list)          #: profile -> [(首步, 末步, mean_loss)]
cur_p, cur = None, []
for s, l in losses:
    p = step2prof.get(s)
    if p != cur_p:
        if cur:
            visits[cur_p].append(cur)
        cur_p, cur = p, []
    cur.append((s, l))
if cur:
    visits[cur_p].append(cur)
for p, vs in sorted(visits.items(), key=lambda kv: -len(kv[1])):
    if len(vs) < 2:
        continue
    first, last = vs[0], vs[-1]
    f = sum(l for _, l in first) / len(first)
    t = sum(l for _, l in last) / len(last)
    print("  %-20s 访问 %2d 次 · 首次 step %5d mean %.3f → 末次 step %5d mean %.3f  (%+.3f)"
          % (p, len(vs), first[0][0], f, last[-1][0], t, t - f))
