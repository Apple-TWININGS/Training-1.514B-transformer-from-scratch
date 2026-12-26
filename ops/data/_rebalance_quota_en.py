# -*- coding: utf-8 -*-
"""v1.0 配额调整：英文 1.18B → 3.0B（海外用户，英文必须能用）（2026-11-13）

原则：**总量保持 29.487B 不变**，只调桶间分配。
  增：en_other 1.18 → 3.00（+1.82）
  减：ultrafine_zh 1.30 → 1.06（−0.24，这是可用量上限）
      code        7.72 → 7.12（−0.60，可用 16.01B，2.25×）
      mnbvc_clean 4.50 → 4.00（−0.50，可用 9.13B，2.28×）
      zh_web      4.65 → 4.168（−0.482，可用 12.24B，2.93×）
净变化 = +1.82 − 0.24 − 0.60 − 0.50 − 0.48 = 0
"""
import json
import shutil

P = "<HOME>/v21/v21_quota_ACTIVE.json"
raw = json.load(open(P, encoding="utf-8"))
q = raw["by_bucket"]
before_total = sum(q.values())

CHANGES = {
    "en_other": 3_000_000_000,
    "ultrafine_zh": 1_060_000_000,
    "code": 7_119_000_000,
    "mnbvc_clean": 4_000_000_000,
    "zh_web": 4_168_000_000,
}

print(f"调整前合计 {before_total/1e9:.3f}B · {len(q)} 桶")
for k, v in CHANGES.items():
    old = q.get(k, 0)
    q[k] = v
    print(f"  {k:<14}{old/1e9:>7.3f}B → {v/1e9:>7.3f}B  ({v-old:+.3f}B)")

after_total = sum(q.values())
print(f"调整后合计 {after_total/1e9:.3f}B")
assert abs(after_total - before_total) < 1, "总量变了，检查分摊"

raw["by_bucket"] = q
raw["note_20261113"] = ("英文 1.18→3.00（海外用户，英文能力必须可用）；"
                        "ultrafine_zh 降到可用量上限 1.06；code/mnbvc_clean/zh_web 各让出余量；总量不变")
shutil.copy2(P, P + ".bak-20261113-before-en")
json.dump(raw, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("已写入（备份 .bak-20261113-before-en）")
print(f"en_other 占比 {q['en_other']/after_total:.2%}（原 {1180000000/before_total:.2%}）")
