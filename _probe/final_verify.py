import json
d = json.load(open(r"D:\my_projects\Training-a-transformer-from-scratch\_probe\v2_source_exact_final.json", encoding="utf-8"))
t = d["totals"]; g = d["grand_num_rows"]
print("files:", len(d["files"]), "errors:", d["errors"])
print("sum(totals) =", sum(t.values()), " grand =", g)
print("sum==grand:", sum(t.values()) == g, " grand==187668844:", g == 187668844)
for k, v in sorted(t.items(), key=lambda x: -x[1]):
    print(f"  {k:<18}{v:>12,}  {v/g*100:8.4f}%")
print("distinct per-file signatures:", len(d["signatures"]))

j = json.load(open(r"D:\my_projects\Training-a-transformer-from-scratch\_probe\ic2_per_industry.json", encoding="utf-8"))
zh = j["zh_bytes"]; en = j["en_bytes"]
print("\nIC2 industries:", len(j["per_industry"]))
print("zh_bytes =", f"{zh:,}", " en_bytes =", f"{en:,}")
print("total =", f"{zh+en:,}", f"({(zh+en)/1e12:.4f} TB)")
print("zh files =", sum(r["zh_files"] for r in j["per_industry"]),
      " en files =", sum(r["en_files"] for r in j["per_industry"]))
