# -*- coding: utf-8 -*-
"""给复读体检的各测量点补上「当时在读哪个 profile」。"""
import json
import pathlib
from collections import Counter

d = json.loads(pathlib.Path("<HOME>/_replay_map.json").read_text(encoding="utf-8"))
m = {s: p for s, p, _ in d["per_step"]}
print("重放覆盖到 step %d\n" % d["target"])
print("  %-8s %-16s %-18s %s" % ("step", "该步 profile", "±325 主导", "备选"))
for st in (26000, 50500, 63000, 75500, 101000, 126000):
    if st > d["target"]:
        print("  %-8d （超出重放范围）" % st)
        continue
    c = Counter(m[s] for s in range(max(1, st - 325), st + 326) if s in m)
    top = c.most_common(2)
    print("  %-8d %-16s %-18s %s"
          % (st, m.get(st, "?"), top[0][0] if top else "?",
             ", ".join("%s:%d" % (k, v) for k, v in top[1:])))
