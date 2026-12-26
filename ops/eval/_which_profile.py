import json
from collections import Counter

d = json.load(open("<HOME>/_replay_map.json", encoding="utf-8"))
m = {s: (p, sh) for s, p, sh in d["per_step"]}
print("重放到 step", d["target"])
print()
for st in (26000, 50500, 63000, 65500):
    p, sh = m.get(st, ("?", "?"))
    print("step %6d -> %-18s %s" % (st, p, sh))
print()
for st in (26000, 50500, 63000):
    lo, hi = max(1, st - 325), st + 325
    c = Counter(m[s][0] for s in range(lo, hi) if s in m)
    print("step %6d 邻域(±325)主导 profile: %s" % (st, c.most_common(2)))
