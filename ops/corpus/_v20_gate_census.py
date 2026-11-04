import json
import collections

m = json.load(open("/root/autodl-tmp/corpus-v20/manifest.json"))
P = m["profiles"]
c = collections.Counter(bool(v.get("cleaned")) for v in P.values())
print("profile 数", len(P))
print("  cleaned=True :", c.get(True, 0))
print("  cleaned 缺失/False :", c.get(False, 0))
print("  带 origin 标记 :", sum(1 for v in P.values() if v.get("origin")))
no = [k for k, v in P.items() if not v.get("cleaned")]
print("  未标 cleaned 的 profile（前 12）:", no[:12])
origins = collections.Counter(str(v.get("origin")) for v in P.values())
print("\n  origin 分布（前 8）:", origins.most_common(8))
#: 代码类 profile 是否带 dedup 证据
ev = m.get("dedup_checked_evidence") or {}
print("\nmanifest 里的闸门证据字段：", list(ev.keys()))
for k, v in ev.items():
    if k != "stamped_at":
        print(f"  {k}: {str(v)[:100]}")
