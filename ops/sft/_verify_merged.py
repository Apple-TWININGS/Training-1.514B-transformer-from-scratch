# -*- coding: utf-8 -*-
"""核对合并后的 SFT：internal 子集规模、RKEF 条目、标签分布。"""
import json
import pathlib
from collections import Counter

P = pathlib.Path("/root/autodl-tmp/sft/pair_v9_clean2.json")
d = json.loads(P.read_text(encoding="utf-8"))
it = d["sft"] if isinstance(d, dict) else d
c = Counter(x.get("tag", "?") for x in it)
print("总条数", len(it))
for k in ("internal", "internal_v2"):
    print("  %-14s %d 条（%.2f%%）" % (k, c.get(k, 0), 100 * c.get(k, 0) / len(it)))
p = c.get("internal", 0) + c.get("internal_v2", 0)
print("  两者合计      %d 条（%.2f%%）" % (p, 100 * p / len(it)))
rk = [x for x in it if "RKEF" in (x.get("prompt", "") + x.get("answer", ""))]
print("  含 RKEF 的条目 %d" % len(rk))
for x in rk[:2]:
    print("     Q:", x["prompt"].replace("\n", " ")[:90])
print("\ntag 前 16：")
for k, v in c.most_common(16):
    print("  %-18s %7d  %5.2f%%" % (k, v, 100 * v / len(it)))
