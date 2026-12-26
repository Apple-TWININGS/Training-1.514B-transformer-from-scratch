# -*- coding: utf-8 -*-
"""确认：7 个掩码 mismatch 的 profile 分别属于哪个桶，以及 v3 里这些桶是加权还是降权。"""
import ast
import json
import pathlib

ROOT = pathlib.Path("<HOME>/repo")
MISMATCH = ["books_v5", "dl_en", "dl_wiki_zh", "news", "skypile_019",
            "skypile_worker", "zh_extra"]
BUCKETS = None
for n in ast.parse((ROOT / "ops/train/_train_1b_v2.py").read_text(encoding="utf-8")).body:
    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "BUCKETS":
        BUCKETS = ast.literal_eval(n.value)
        break

V3 = {"ultrafine_zh": 1.8, "code": 0.6, "cot_math": 1.6, "books_zh": 3.0,
      "wiki": 1.8, "zh_pro": 2.5, "novel": 2.0, "instr_seed": 5.0, "ind": 2.0,
      "zh_web": 0.4, "en_other": 0.5, "math": 1.5}
CUR = {"ultrafine_zh": 2.0, "cot_math": 2.0, "books_zh": 1.5, "novel": 1.5,
       "wiki": 1.5, "zh_pro": 1.5, "ind": 1.2, "instr_seed": 3.0, "zh_web": 0.5,
       "en_other": 0.6, "code": 0.7, "math": 1.0}

print("  %-16s %-12s %8s %8s   %s" % ("mismatch profile", "所属桶", "现状", "v3", "影响"))
for p in MISMATCH:
    b = next((k for k, ws in BUCKETS.items() if p in ws), "（未归属）")
    c, v = CUR.get(b, 1.0), V3.get(b, 1.0)
    tag = "⚠️ 抬权重" if v > c else ("降权重（无所谓）" if v < c else "不变")
    print("  %-16s %-12s %8.1f %8.1f   %s" % (p, b, c, v, tag))

print("\n=== v3 里被抬权重的桶，是否含 mismatch profile ===")
for b in sorted(V3, key=lambda x: -(V3[x] - CUR.get(x, 1.0))):
    if V3[b] <= CUR.get(b, 1.0):
        continue
    mm = [p for p in BUCKETS.get(b, []) if p in MISMATCH]
    print("  %-16s %.1f -> %.1f  mismatch: %s"
          % (b, CUR.get(b, 1.0), V3[b], mm or "无"))
