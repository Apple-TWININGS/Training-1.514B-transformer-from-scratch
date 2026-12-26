# -*- coding: utf-8 -*-
"""算清 novel（以及同批被点名的 books_zh）到底重复几轮、谁有余量接。"""
import json
import pathlib

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
PROF = pathlib.Path("<HOME>/v21/v21_profiles_v3.json")

q = json.loads(QUOTA.read_text(encoding="utf-8"))
by_bucket = q["by_bucket"]
prof = json.loads(PROF.read_text(encoding="utf-8"))
total = sum(by_bucket.values())

#: 桶 → profile 列表（从训练器源码取，避免手抄）
import ast
src = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py").read_text(encoding="utf-8")
BUCKETS = None
for n in ast.parse(src).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break

print("配额合计 = %.3fB token（%d 个桶）" % (total / 1e9, len(by_bucket)))
print("profile 权重表 = %d 条\n" % len(prof))

rows = []
for b, tok in sorted(by_bucket.items(), key=lambda kv: -kv[1]):
    profs = BUCKETS.get(b, [])
    for p in profs:
        mt = float(prof.get(p, {}).get("masked_tokens") or 0)
        rows.append((b, p, tok, mt, tok / mt if mt else float("inf")))

print("=== 每个桶的「配额 / 掩码可用 / 轮数」===")
print("  %-16s %-20s %10s %10s %8s" % ("bucket", "profile", "配额token", "掩码可用", "轮数"))
for b, p, tok, mt, ep in sorted(rows, key=lambda r: -r[4]):
    flag = "  🔴" if ep > 4 else ("  🟡" if ep > 1.5 else "")
    print("  %-16s %-20s %10.1fM %10.1fM %8.2f%s"
          % (b, p, tok / 1e6, mt / 1e6, ep, flag))

print("\n=== 单 profile 桶 vs 多 profile 桶（轮数按桶总额/桶内可用总额）===")
print("  %-16s %10s %10s %8s %s" % ("bucket", "配额token", "桶内可用", "轮数", "profile 数"))
for b, tok in sorted(by_bucket.items(), key=lambda kv: -kv[1]):
    profs = BUCKETS.get(b, [])
    avail = sum(float(prof.get(p, {}).get("masked_tokens") or 0) for p in profs)
    ep = tok / avail if avail else float("inf")
    flag = "  🔴" if ep > 4 else ("  🟡" if ep > 1.5 else "")
    print("  %-16s %10.1fM %10.1fM %8.2f %d%s"
          % (b, tok / 1e6, avail / 1e6, ep, len(profs), flag))

#: novel / books_zh 的具体账
print("\n=== 被点名的两个桶的账 ===")
for b in ("novel", "books_zh"):
    if b not in by_bucket:
        print("  %s：不在配额里" % b)
        continue
    tok = by_bucket[b]
    profs = BUCKETS.get(b, [])
    avail = sum(float(prof.get(p, {}).get("masked_tokens") or 0) for p in profs)
    print("  %-10s 配额 %.1fM token（占 %.2f%%）· 桶内可用 %.1fM · 轮数 %.2f"
          % (b, tok / 1e6, 100 * tok / total, avail / 1e6, tok / avail))
    print("            profiles = %s" % profs)
    for p in profs:
        mt = float(prof.get(p, {}).get("masked_tokens") or 0)
        raw = prof.get(p, {})
        print("            %-14s masked %.1fM · 其它字段 %s"
              % (p, mt / 1e6, {k: v for k, v in raw.items() if k != "masked_tokens"}))

#: 谁有余量
print("\n=== 有余量的桶（轮数 < 0.80，可以接量）===")
for b, tok in sorted(by_bucket.items(), key=lambda kv: -kv[1]):
    avail = sum(float(prof.get(p, {}).get("masked_tokens") or 0) for p in BUCKETS.get(b, []))
    ep = tok / avail if avail else 99
    if ep < 0.80:
        print("  %-16s 轮数 %.2f · 还能再接 %.1fM token"
              % (b, ep, avail * 0.80 - tok if avail else 0))
