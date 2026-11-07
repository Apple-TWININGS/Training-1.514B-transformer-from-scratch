# -*- coding: utf-8 -*-
"""查 math 桶 loss 掉到 0.95 是怎么回事。

两条证据一起看：
  1) log.jsonl 里按 profile 分组的 loss 统计（新日志带 bucket/profile 字段）
  2) 每个 profile 在配额里被要求训练多少遍（轮数）—— 轮数高 + loss 低 = 背样本
"""
import json
import pathlib
import statistics as st
from collections import defaultdict

LOGJ = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
QUOTA = pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
PROF = pathlib.Path("/root/v21/v21_profiles_v3.json")
TOKENS = 31_000_000_000

byp = defaultdict(list)
total = 0
for line in LOGJ.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    total += 1
    p = r.get("profile")
    if not p:
        continue
    byp[p].append((int(r["step"]), float(r["loss"]), r.get("bucket")))

print("log 总行数 %d · 带 profile 字段的 %d 行（重启后才有）"
      % (total, sum(len(v) for v in byp.values())))

#: 最近 12 条 math 桶原始日志，确认 0.95 出现在哪一步、哪个 profile
allrows_raw = []
for line in LOGJ.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    r = json.loads(line)
    if r.get("bucket") == "math":
        allrows_raw.append(r)
print("\n=== math 桶最近 12 条原始日志 ===")
for r in allrows_raw[-12:]:
    print("  step %7d  loss %6.4f  %-16s gnorm %s"
          % (r["step"], r["loss"], r.get("profile", "?"), r.get("gnorm", "?")))


print("\n=== math 桶各 profile 的 loss ===")
print("  %-16s %4s %8s %8s %8s %8s  %s" % ("profile", "n", "均值", "中位", "最小", "最大", "首->末"))
math_rows = []
for p, xs in byp.items():
    if xs[0][2] != "math":
        continue
    v = [l for _, l, _ in xs]
    math_rows.append((st.mean(v), p, len(v), st.median(v), min(v), max(v), xs[0][1], xs[-1][1], v))
for mean, p, n, med, lo, hi, f, l, v in sorted(math_rows):
    half = len(v) // 2
    a = st.mean(v[:half]) if half else mean
    b = st.mean(v[half:]) if half else mean
    print("  %-16s %4d %8.3f %8.3f %8.3f %8.3f  %.2f->%.2f (%+.2f)"
          % (p, n, mean, med, lo, hi, a, b, b - a))

print("\n=== 各 profile 的 loss 最低 8 个（全桶）===")
allrows = []
for p, xs in byp.items():
    v = [l for _, l, _ in xs]
    if len(v) >= 10:
        allrows.append((st.mean(v), p, xs[0][2], len(v), min(v)))
for mean, p, b, n, lo in sorted(allrows)[:8]:
    print("  %-16s bucket=%-10s n=%-4d 均值 %.3f 最小 %.3f" % (p, b, n, mean, lo))

#: ── 轮数 ──
q = json.loads(QUOTA.read_text(encoding="utf-8"))["by_bucket"]
tab = json.loads(PROF.read_text(encoding="utf-8"))
qsum = sum(q.values())
print("\n=== 各 profile 被要求训练多少遍（仅 math 桶）===")
print("  %-16s %12s %14s %10s" % ("profile", "可用token", "配额内token", "轮数"))
for p, v in tab.items():
    bucket = None
    #: profiles_v3 是 profile -> 权重；桶归属从 BUCKETS 推，这里只看 math 里出现过的
    if p not in {x[1] for x in math_rows}:
        continue
    avail = float(v.get("masked_tokens") or 0)
    #: 配额里 math 桶总量 × 该 profile 权重占比
    math_q = q.get("math", 0)
    wsum = sum(float(t.get("masked_tokens") or 0)
               for k, t in tab.items() if k in {x[1] for x in math_rows})
    share = math_q * (avail / wsum) if wsum else 0
    print("  %-16s %11.1fM %13.1fM %9.2f×"
          % (p, avail / 1e6, share / 1e6, share / max(avail, 1e6)))
