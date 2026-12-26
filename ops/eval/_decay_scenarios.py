# -*- coding: utf-8 -*-
"""对比退火配比的几个方案：现状 vs 降 math vs 降 math+cot_math。"""
import json
import pathlib

import yaml

cfg = yaml.safe_load(pathlib.Path("<HOME>/repo/config-1_5b.yaml").read_text(encoding="utf-8"))
q = json.loads(pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
               .read_text(encoding="utf-8"))["by_bucket"]
stages = [float(x) for x in str(cfg["train"]["stages"]).split(",")]
TOTAL_STEPS = 1_261_393
DECAY_STEPS = TOTAL_STEPS - int(TOTAL_STEPS * stages[1])
BUDGET = DECAY_STEPS * 24_576
cur = cfg["train"]["mix"]["decay"]

SCEN = {
    "现状": dict(cur),
    "A 降 math(1.2)/cot_math(1.8)": {**cur, "math": 1.2, "cot_math": 1.8},
    "B 降 math(1.0)/cot_math(1.5)": {**cur, "math": 1.0, "cot_math": 1.5},
    "C 只降 math(1.0)": {**cur, "math": 1.0},
    "B+ 再抬 books/novel/wiki": {**cur, "math": 1.0, "cot_math": 1.5,
                                 "books_zh": 2.0, "novel": 2.0, "wiki": 1.8},
}

qs = sum(q.values())
def alloc(mult):
    eff = {b: v / qs * mult.get(b, 1.0) for b, v in q.items()}
    s = sum(eff.values())
    return {b: e / s * BUDGET for b, e in eff.items()}

base = alloc(cur)
print("退火预算 %.3fB（step %d 起）\n" % (BUDGET / 1e9, int(TOTAL_STEPS * stages[1])))
print("  %-16s %12s %12s %12s %12s" % ("bucket", "现状", "A", "B", "B+"))
cols = {k: alloc(v) for k, v in SCEN.items()}
for b in sorted(base, key=lambda x: -base[x]):
    row = "  %-16s" % b
    for k in SCEN:
        row += " %11.1fM" % (cols[k][b] / 1e6)
    print(row)

print("\n=== 与现状的差 ===")
for k in list(SCEN)[1:]:
    print("\n%s：" % k)
    d = {b: cols[k][b] - base[b] for b in base}
    for b, v in sorted(d.items(), key=lambda kv: -abs(kv[1]))[:6]:
        print("  %-16s %+8.1fM" % (b, v / 1e6))
