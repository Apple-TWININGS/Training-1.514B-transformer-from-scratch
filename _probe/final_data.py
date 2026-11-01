import collections, json, urllib.request
from huggingface_hub import HfApi

api = HfApi()
out = {}
# per-industry chinese vs english bytes for IndustryCorpus2
per = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
for it in api.list_repo_tree("BAAI/IndustryCorpus2", repo_type="dataset", recursive=True, expand=True):
    p = getattr(it, "path", None); s = getattr(it, "size", None)
    if not p or not s or not p.endswith(".parquet"):
        continue
    parts = p.split("/")
    if len(parts) < 4:
        continue
    ind, lang, tier = parts[0], parts[1], parts[2]
    per[ind][lang][0] += 1
    per[ind][lang][1] += s
rows = []
for ind, langs in per.items():
    zh = langs["chinese"]; en = langs["english"]
    rows.append((ind, zh[0], zh[1], en[0], en[1]))
rows.sort(key=lambda r: -r[2])
print(f"{'industry':<58}{'zh_files':>9}{'zh_GB':>9}{'en_files':>9}{'en_GB':>9}")
for ind, zf, zb, ef, eb in rows:
    print(f"{ind:<58}{zf:>9}{zb/1e9:>9.2f}{ef:>9}{eb/1e9:>9.2f}")
tzh = sum(r[2] for r in rows); ten = sum(r[4] for r in rows)
print(f"{'TOTAL':<58}{sum(r[1] for r in rows):>9}{tzh/1e9:>9.2f}{sum(r[3] for r in rows):>9}{ten/1e9:>9.2f}")
print(f"zh+en total = {(tzh+ten)/1e12:.4f} TB")
json.dump({"per_industry": [{"industry": r[0], "zh_files": r[1], "zh_bytes": r[2],
                            "en_files": r[3], "en_bytes": r[4]} for r in rows],
           "zh_bytes": tzh, "en_bytes": ten},
          open(r"D:\my_projects\Training-a-transformer-from-scratch\_probe\ic2_per_industry.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

def g(u):
    return json.loads(urllib.request.urlopen(u, timeout=180).read().decode("utf-8"))
print("\n=== BAAI/IndustryCorpus (v1) industry_type frequencies ===")
try:
    r = g("https://datasets-server.huggingface.co/statistics?dataset=BAAI/IndustryCorpus&config=default&split=train&column=industry_type")
    for st in r["statistics"]:
        if st["column_name"] == "industry_type":
            print(json.dumps(st["column_statistics"], ensure_ascii=False))
    print("num_examples=", r["num_examples"], "partial=", r["partial"])
except Exception as e:
    print("ERR", e)
