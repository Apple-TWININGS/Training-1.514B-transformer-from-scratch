# -*- coding: utf-8 -*-
"""算准「桶内每个 profile 的真实轮数」——桶级轮数会把问题平均掉。

桶内按 pw 分份额：profile 份额 = 桶配额 × pw_p / Σpw
真实轮数 = profile 份额 / 该 profile 的实际可用量（扫掩码后）
"""
import json
import pathlib

import numpy as np

MASKS = pathlib.Path("/root/v21/masks")
NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
V20 = pathlib.Path("/root/autodl-tmp/corpus-v20")
QUOTA = pathlib.Path("/root/v21/v21_quota_ACTIVE.json")
PROF_F = pathlib.Path("/root/v21/v21_profiles_v3.json")

q = json.loads(QUOTA.read_text(encoding="utf-8"))["by_bucket"]
prof_tbl = json.loads(PROF_F.read_text(encoding="utf-8"))
import ast
SRC = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py")
BUCKETS = None
for n in ast.parse(SRC.read_text(encoding="utf-8")).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break

#: 直接复用刚才扫出来的可用量（只覆盖需要复核的桶）
AVAIL = {
    "arxiv_ml": 306.9e6, "md_math": 2.8e6, "megamath": 3338.4e6,
    "cot_math": 829.9e6, "math_numina": 58.4e6,
}

print("=== math / cot_math 桶内逐 profile 的真实轮数 ===")
print("  %-14s %10s %10s %10s %8s" % ("profile", "pw(表)", "份额token", "实际可用", "轮数"))
for bucket in ("math", "cot_math"):
    profs = BUCKETS[bucket]
    pw = {p: float(prof_tbl.get(p, {}).get("masked_tokens") or 1) for p in profs}
    tot = sum(pw.values())
    qt = q[bucket]
    for p in profs:
        share = qt * pw[p] / tot
        av = AVAIL.get(p)
        if av is None:
            print("  %-14s %10.1fM %10.1fM %10s %8s" % (p, pw[p] / 1e6, share / 1e6, "?", "?"))
            continue
        ep = share / av
        flag = "  🔴 超 4 轮硬线" if ep > 4 else ("  🟡" if ep > 1.5 else "  ✅")
        print("  %-14s %10.1fM %10.1fM %10.1fM %8.2f%s"
              % (p, pw[p] / 1e6, share / 1e6, av / 1e6, ep, flag))
    print("  -- %s 桶合计：配额 %.1fM / 可用 %.1fM = %.2f 轮\n"
          % (bucket, qt / 1e6, sum(AVAIL[p] for p in profs if p in AVAIL) / 1e6,
             qt / sum(AVAIL[p] for p in profs if p in AVAIL)))

#: 这两个 profile 在总预算里占多少
total = sum(q.values())
for p, av in AVAIL.items():
    for bucket in ("math", "cot_math"):
        if p in BUCKETS[bucket]:
            profs = BUCKETS[bucket]
            pw = {x: float(prof_tbl.get(x, {}).get("masked_tokens") or 1) for x in profs}
            share = q[bucket] * pw[p] / sum(pw.values())
            print("  %-14s 占整个 31B 的 %.3f%%（%.1fM token）"
                  % (p, 100 * share / total, share / 1e6))
