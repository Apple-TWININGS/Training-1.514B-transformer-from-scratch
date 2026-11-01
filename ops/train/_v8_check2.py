import json, os
rows = [json.loads(l) for l in open("/root/_v8work/p2_pairs.jsonl") if l.strip()]
pairs = [r for r in rows if r.get("kind") is None]
sh = lambda n: n.startswith("za__") or n.startswith("zn__")
zz = [p for p in pairs if sh(p["a"]) and sh(p["b"])]
v = [max(p["cont_ab"], p["cont_ba"]) for p in zz]
print("za/zn internal pairs: n=%d  min=%.4f%%  max=%.4f%%  mean=%.4f%%"
      % (len(zz), 100 * min(v), 100 * max(v), 100 * sum(v) / len(v)))
print("over 1%%: %d ; over 2%%: %d ; over 5%%: %d"
      % (sum(1 for x in v if x > 0.01), sum(1 for x in v if x > 0.02), sum(1 for x in v if x > 0.05)))
top = sorted(zz, key=lambda p: -max(p["cont_ab"], p["cont_ba"]))[:3]
for p in top:
    print("  top: %s %s %.4f%% / %.4f%%" % (p["a"], p["b"], 100 * p["cont_ab"], 100 * p["cont_ba"]))
low = sorted(zz, key=lambda p: -max(p["cont_ab"], p["cont_ba"]))[-3:]
for p in low:
    print("  low: %s %s %.4f%% / %.4f%%" % (p["a"], p["b"], 100 * p["cont_ab"], 100 * p["cont_ba"]))

b = json.load(open("/root/autodl-tmp/corpus-v8/_build.json"))
tot = sum(v["tokens_out"] * 2 for v in b.values() if v["mode"] == "rebuild")
print("rebuilt bytes total = %d (%.2f GiB)" % (tot, tot / 2**30))
for n, v in sorted(b.items()):
    if v["mode"] == "rebuild":
        print("  %-16s %d bytes" % (n, v["tokens_out"] * 2))
print("n link=%d  n rebuild=%d" % (sum(1 for v in b.values() if v["mode"] == "link"),
                                   sum(1 for v in b.values() if v["mode"] == "rebuild")))
