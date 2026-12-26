# -*- coding: utf-8 -*-
"""退火配比最优方案：算出各桶的退火份额 + 全程总轮数（硬约束检查）。

约束：
  · 配额已经定死 31B（base+mid 按配额走，只有 decay 阶段按乘数重分配）
  · 任何桶的全程总轮数不应超过 ~1.2（否则开始背样本）
"""
import ast
import json
import pathlib

import yaml

ROOT = pathlib.Path("<HOME>/repo")
cfg = yaml.safe_load((ROOT / "config-1_5b.yaml").read_text(encoding="utf-8"))
q = json.loads(pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
               .read_text(encoding="utf-8"))["by_bucket"]
tab = json.loads(pathlib.Path("<HOME>/v21/v21_profiles_v3.json")
                 .read_text(encoding="utf-8"))
stages = [float(x) for x in str(cfg["train"]["stages"]).split(",")]
TOTAL_STEPS, PER_STEP = 1_261_393, 24_576
TOKENS = int(cfg["train"]["tokens"])
DEC0 = int(TOTAL_STEPS * stages[1])
DECAY_TOK = (TOTAL_STEPS - DEC0) * PER_STEP
BASE_TOK = TOKENS - DECAY_TOK

#: 取 BUCKETS 映射
BUCKETS = None
for n in ast.parse((ROOT / "ops/train/_train_1b_v2.py").read_text(encoding="utf-8")).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break
avail = {b: 0.0 for b in q}
for b, ps in BUCKETS.items():
    for p in ps:
        avail[b] = avail.get(b, 0.0) + float((tab.get(p) or {}).get("masked_tokens") or 0)

CUR = cfg["train"]["mix"]["decay"]
PLANS = {
    "现状（math 已降到1.0）": dict(CUR),
    "math 恢复 1.5": {**CUR, "math": 1.5},
    "最优方案 v3": {**CUR, "ultrafine_zh": 1.8, "code": 0.6, "cot_math": 1.6,
                    "books_zh": 3.0, "wiki": 1.8, "zh_pro": 2.5, "novel": 2.0,
                    "instr_seed": 5.0, "ind": 2.0, "zh_web": 0.4, "en_other": 0.5,
                    "math": 1.5},
}
qs = sum(q.values())
print("总预算 %.1fB · 退火 %.3fB（step %d 起）· base+mid %.3fB\n"
      % (TOKENS / 1e9, DECAY_TOK / 1e9, DEC0, BASE_TOK / 1e9))

for name, m in PLANS.items():
    eff = {b: v / qs * m.get(b, 1.0) for b, v in q.items()}
    s = sum(eff.values())
    print("=== %s ===" % name)
    print("  %-16s %10s %10s %10s %9s  %s"
          % ("bucket", "退火token", "全程token", "可用", "总轮数", "↑1.2轮?"))
    bad = []
    for b in sorted(q, key=lambda x: -(eff[x] / s)):
        dt = eff[b] / s * DECAY_TOK
        tot = q[b] / qs * BASE_TOK + dt
        ep = tot / max(avail.get(b, 1), 1)
        flag = "⚠️" if ep > 1.2 else ""
        if flag:
            bad.append((b, ep))
        print("  %-16s %9.1fM %9.1fM %9.1fM %8.2f×  %s"
              % (b, dt / 1e6, tot / 1e6, avail.get(b, 0) / 1e6, ep, flag))
    print("  超 1.2 轮的桶：%s\n" % (bad or "无"))
