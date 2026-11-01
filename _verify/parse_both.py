import json, os

tmp = os.environ.get("TEMP")


def report(label, full_file, tree_file):
    print("############", label, "############")
    d = json.load(open(os.path.join(tmp, full_file), encoding="utf-8"))
    print("TOP-LEVEL KEYS:", list(d.keys()))
    print("gated:", repr(d.get("gated")))
    print("private:", repr(d.get("private")))
    print("disabled:", repr(d.get("disabled")))
    print("license (top-level):", repr(d.get("license")))
    print("tags:", json.dumps(d.get("tags"), ensure_ascii=False))
    print("top-level 'configs' present:", "configs" in d)
    print("top-level 'dataset_info' present:", "dataset_info" in d)
    cd = d.get("cardData", {})
    print("cardData KEYS:", list(cd.keys()))
    print()
    print("=== " + label + " cardData (FULL RAW JSON) ===")
    print(json.dumps(cd, ensure_ascii=False, indent=2))
    print()
    print("=== " + label + " cardData.dataset_info RAW ===")
    print(json.dumps(cd.get("dataset_info"), ensure_ascii=False, indent=2))
    print()
    print("=== " + label + " cardData.configs RAW ===")
    print(json.dumps(cd.get("configs"), ensure_ascii=False, indent=2))
    print()
    sib = d.get("siblings") or []
    print("siblings count:", len(sib))
    print("siblings[:3] RAW:", json.dumps(sib[:3], ensure_ascii=False))
    print("any sibling has 'size':", any(isinstance(s, dict) and "size" in s for s in sib))
    print()

    tree = json.load(open(os.path.join(tmp, tree_file), encoding="utf-8"))
    files = [e for e in tree if e.get("type") == "file"]
    dirs = [e for e in tree if e.get("type") != "file"]
    total = sum(int(e["size"]) for e in files)
    pq = [e for e in files if e["path"].lower().endswith(".parquet")]
    pq_total = sum(int(e["size"]) for e in pq)
    print("TREE entries:", len(tree), "| files:", len(files), "| non-file entries:", len(dirs))
    print("TREE first entry RAW:", json.dumps(tree[0], ensure_ascii=False))
    print()
    print("--- EVERY FILE: path<TAB>size (verbatim) ---")
    for e in files:
        print("%s\t%s" % (e["path"], e["size"]))
    print()
    print("NON-PARQUET files and their sizes:")
    for e in files:
        if not e["path"].lower().endswith(".parquet"):
            print("  %s\t%s" % (e["path"], e["size"]))
    print()
    print("SUM all files (bytes)      =", total)
    print("SUM .parquet files (bytes) =", pq_total)
    print("parquet file count         =", len(pq))
    print()
    print("--- largest 3 parquet files ---")
    for e in sorted(pq, key=lambda x: -int(x["size"]))[:3]:
        print("  %s\t%s" % (e["path"], e["size"]))
    print()
    print("shard naming pattern -> directory+prefix+index+total:")
    print("  dirname:", os.path.dirname(pq[0]["path"]))
    print("  basename sample:", os.path.basename(pq[0]["path"]))
    print("  first parquet path verbatim:", pq[0]["path"])
    print("  last  parquet path verbatim:", pq[-1]["path"])
    print("  any path matching data/train-00000-of-00008.parquet:",
          any(e["path"] == "data/train-00000-of-00008.parquet" for e in files))
    print("############ end", label, "############")
    print()
    return total, pq_total


report("github-code-clean", "clean_full.json", "clean_tree.json")
report("github-code (non-clean)", "plain_full.json", "plain_tree.json")
