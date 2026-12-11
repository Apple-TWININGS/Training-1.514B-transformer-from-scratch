import json, os

tmp = os.environ.get("TEMP")

print("=" * 70)
print("datasets-server /info  (github-code-clean)  -- features")
print("=" * 70)
d = json.load(open(os.path.join(tmp, "info_github-code-clean.json"), encoding="utf-8"))
print("TOP-LEVEL KEYS:", list(d.keys()))
print("'partial':", d.get("partial"))
di = d.get("dataset_info", {})
print("dataset_info is dict with", len(di), "configs")
print("CONFIG NAMES:", list(di.keys()))
print()
# distinct feature sets
sigs = {}
for cfg, info in di.items():
    sig = json.dumps(info.get("features"), ensure_ascii=False, sort_keys=True)
    sigs.setdefault(sig, []).append(cfg)
print("DISTINCT feature-sets found:", len(sigs))
for i, (sig, cfgs) in enumerate(sigs.items(), 1):
    print("-" * 60)
    print("FEATURE SET #%d  (used by %d configs; example config: %s)" % (i, len(cfgs), cfgs[0]))
    print("VERBATIM features JSON:")
    print(sig)
    print("VERBATIM features pretty:")
    print(json.dumps(json.loads(sig), ensure_ascii=False, indent=2))
    print("-" * 60)
print()

print("=== FULL raw dataset_info for ONE config verbatim (all-all) ===")
print(json.dumps(di.get("all-all"), ensure_ascii=False, indent=2))
print()

print("=" * 70)
print("datasets-server /info  (github-code NON-clean)  -- raw")
print("=" * 70)
raw = open(os.path.join(tmp, "info_github-code.json"), encoding="utf-8").read()
print("RAW BODY VERBATIM:")
print(raw)
print()

print("=" * 70)
print("datasets-server /parquet (github-code-clean)  -- actual shard URLs")
print("=" * 70)
p = json.load(open(os.path.join(tmp, "parquet_clean.json"), encoding="utf-8"))
print("TOP-LEVEL KEYS:", list(p.keys()))
print("'partial':", p.get("partial"))
pfs = p.get("parquet_files", [])
print("parquet_files count:", len(pfs))
print("FIRST parquet_file entry RAW:")
print(json.dumps(pfs[0], ensure_ascii=False, indent=2))
print()
cfgs = {}
for e in pfs:
    cfgs.setdefault(e["config"], []).append(e)
print("configs present:", list(cfgs.keys()))
for c, lst in cfgs.items():
    print("  config=%-12s shards=%d  first=%s  size=%s" % (c, len(lst), lst[0]["filename"] if "filename" in lst[0] else lst[0].get("url"), lst[0].get("size")))

