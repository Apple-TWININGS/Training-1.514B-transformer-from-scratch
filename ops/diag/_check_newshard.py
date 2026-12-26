import json

d = json.load(open("<HOME>/_replay_map.json"))
seen = {}
for s, p, sh in d["per_step"]:
    if p == "qa_v2":
        seen[sh] = seen.get(sh, 0) + 1
print("重放到 step %d" % d["target"])
print("qa_v2 步数 =", sum(seen.values()))
print("qa_v2 用到的分片：")
for k, v in sorted(seen.items()):
    print("   %-24s %d 步" % (k, v))
print()
print("分片名是否都是清洗产物 qa_v2c_*：",
      all(k.startswith("qa_v2c_") for k in seen) if seen else "本次未抽到 qa_v2")
