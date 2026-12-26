# -*- coding: utf-8 -*-
"""轮数审计 v2：按「配额 → pw 分给 profile → 除以外可采量」算真实轮数。

关键点：桶内权重 pw 就等于各 profile 的 masked_tokens，
所以同一桶内**每个 profile 的轮数都一样** = 桶配额 / 桶内可用总量。
v1 用「桶配额 / 单 profile 可用量」算，把轮数放大了（错）。
"""
import ast
import json
import pathlib

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
PROF = pathlib.Path("<HOME>/v21/v21_profiles_v3.json")
SRC = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")

HARD = 4.0          #: 硬线
WARN = 2.0          #: 提示线

q = json.loads(QUOTA.read_text(encoding="utf-8"))
by_bucket = q["by_bucket"]
prof = json.loads(PROF.read_text(encoding="utf-8"))
total = sum(by_bucket.values())

BUCKETS = None
for n in ast.parse(SRC.read_text(encoding="utf-8")).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break


def masked(p: str) -> float:
    return float(prof.get(p, {}).get("masked_tokens") or 0)


print("配额合计 %.3fB token · %d 个桶 · 权重表 %d 条" % (total / 1e9, len(by_bucket), len(prof)))

rows = []
for b, tok in by_bucket.items():
    profs = BUCKETS.get(b, [])
    avail = sum(masked(p) for p in profs)
    ep = tok / avail if avail else float("inf")
    rows.append((b, tok, avail, ep, profs))

print("\n=== 桶级轮数（配额 / 桶内掩码可用）===")
print("  %-16s %10s %10s %8s %5s" % ("bucket", "配额token", "桶内可用", "轮数", "profile"))
for b, tok, avail, ep, profs in sorted(rows, key=lambda r: -r[3]):
    flag = "  🔴 超硬线" if ep > HARD else ("  🟡" if ep > WARN else "")
    print("  %-16s %9.1fM %9.1fM %8.2f %5d%s" % (b, tok / 1e6, avail / 1e6, ep, len(profs), flag))

over = [r for r in rows if r[3] > WARN]
print("\n=== 超 %.1f 轮的桶：%d 个 ===" % (WARN, len(over)))
for b, tok, avail, ep, profs in sorted(over, key=lambda r: -r[3]):
    print("  %-12s 轮数 %.2f · 配额 %.1fM · 可用 %.1fM · 超额 %.1fM"
          % (b, ep, tok / 1e6, avail / 1e6, (tok - avail) / 1e6))

print("\n=== 有余量的桶（轮数 < 0.80），按可再增量排序 ===")
print("  %-16s %8s %8s" % ("bucket", "轮数", "可再接"))
for b, tok, avail, ep, profs in sorted(rows, key=lambda r: -(r[2] * 0.80 - r[1])):
    if ep < 0.80 and avail:
        print("  %-16s %8.2f %7.1fM" % (b, ep, (avail * 0.80 - tok) / 1e6))

print("\n=== 逐 profile（同桶内轮数相同，因为 pw == masked_tokens）===")
for b, tok, avail, ep, profs in sorted(rows, key=lambda r: -r[3]):
    if len(profs) < 2:
        continue
    w = [masked(p) for p in profs]
    tw = sum(w) or 1
    print("  [%s] 轮数 %.2f" % (b, ep))
    for p, wi in zip(profs, w):
        share = tok * wi / tw
        print("      %-16s 份额 %7.1fM · 可用 %7.1fM · 轮数 %5.2f"
              % (p, share / 1e6, wi / 1e6, share / wi if wi else float("inf")))

#: novel 的具体账
print("\n=== novel 专账 ===")
tok = by_bucket.get("novel", 0)
av = sum(masked(p) for p in BUCKETS.get("novel", []))
print("  配额 %.1fM（占 %.2f%%）· 可用 %.1fM · 轮数 %.2f"
      % (tok / 1e6, 100 * tok / total, av / 1e6, tok / av))
print("  重复多出来的 token = %.1fM = 整个预算的 %.2f%%"
      % ((tok - av) / 1e6, 100 * (tok - av) / total))
print("  若压到 1.00 轮：配额 %.1fM，需转出 %.1fM" % (av / 1e6, (tok - av) / 1e6))
for b in ("ultrafine_zh", "zh_web", "dialog", "parallel_zh_en", "annual_report"):
    if b not in by_bucket:
        continue
    t2 = by_bucket[b]
    a2 = sum(masked(p) for p in BUCKETS.get(b, []))
    new_ep = (t2 + (tok - av)) / a2 if a2 else 0
    print("    转给 %-14s → 轮数 %.2f → %.2f（占比 %.2f%% → %.2f%%）"
          % (b, t2 / a2, new_ep, 100 * t2 / total, 100 * (t2 + tok - av) / total))
