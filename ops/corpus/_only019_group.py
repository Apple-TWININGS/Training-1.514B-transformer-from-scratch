# -*- coding: utf-8 -*-
"""把 019 独有清单按目录分组打印，并按扩展名/目录看体量。"""
from collections import Counter
from pathlib import Path

only = [ln.strip() for ln in Path(r"D:\_only019.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
print("独有", len(only))
c = Counter(p.split("/")[0] for p in only)
for k, v in c.most_common():
    print(f"  {k:22s} {v}")
print("\n--- arms/ 独有 ---")
for p in sorted(x for x in only if x.startswith("arms/")):
    print("  ", p)
print("\n--- pretrain500/ 独有 ---")
for p in sorted(x for x in only if x.startswith("pretrain500/")):
    print("  ", p)
print("\n--- 其它大目录独有 ---")
for p in sorted(x for x in only if not x.startswith(("arms/", "pretrain500/", "_archived_evidence/"))):
    print("  ", p)
