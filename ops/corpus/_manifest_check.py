import json
import pathlib

m = json.loads(pathlib.Path(r"D:\my_projects\_dsh_gpu\_manifest_65k.json").read_text(encoding="utf-8"))
ps = m["profiles"]
tot = sum(v.get("train_tokens", 0) for v in ps.values())
val = sum(v.get("val_tokens", 0) for v in ps.values())
print("profiles:", len(ps))
print("train total %.4f B" % (tot / 1e9))
print("val total   %.4f B" % (val / 1e9))
print("caps:", m.get("caps"))
print("shard_tokens:", m.get("shard_tokens"))
rows = sorted(((k, v.get("train_tokens", 0), v.get("source_files"), len(v.get("shards", [])),
                v.get("stop_reason")) for k, v in ps.items()), key=lambda x: -x[1])
for k, t, sf, sh, why in rows:
    print(f"{k:10s} {t/1e9:8.4f} B · files={sf} · shards={sh} · {why}")
print()
print("sum minus code :", round((tot - ps["code"]["train_tokens"]) / 1e9, 4))
print("sum of 24 big  :", round(sum(t for _, t, *_ in rows[:24]) / 1e9, 4))
print("sum minus tiny(<0.02B):",
      round(sum(t for _, t, *_ in rows if t >= 2e7) / 1e9, 4))
