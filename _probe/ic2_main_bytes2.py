import collections
from huggingface_hub import HfApi

api = HfApi()

def measure(repo, maxdepth=4):
    files = []
    for it in api.list_repo_tree(repo, repo_type="dataset", recursive=True, expand=True):
        p = getattr(it, "path", None)
        sz = getattr(it, "size", None)
        if p and p.endswith(".parquet") and sz:
            files.append((p, sz))
    tot = sum(s for _, s in files)
    print(f"{repo}: parquet_files={len(files)} total_bytes={tot:,} ({tot/1e12:.3f} TB)")
    return files, tot

files, tot = measure("BAAI/IndustryCorpus2")
depth = collections.Counter(len(p.split("/")) for p, _ in files)
print("  path depth histogram:", dict(sorted(depth.items())))
per = collections.defaultdict(lambda: [0, 0])
perq = collections.defaultdict(lambda: [0, 0])
for p, s in files:
    parts = p.split("/")
    if len(parts) >= 4:
        per[parts[0]][0] += 1; per[parts[0]][1] += s
        perq[(parts[1], parts[2])][0] += 1; perq[(parts[1], parts[2])][1] += s
print(f"\n  industries={len(per)}")
for k, (n, b) in sorted(per.items(), key=lambda x: -x[1][1]):
    print(f"    {k:<58} files={n:<5} {b/1e9:8.2f} GB")
print("\n  lang x tier totals:")
for k, (n, b) in sorted(perq.items(), key=lambda x: -x[1][1]):
    print(f"    {k[0]:<10} {k[1]:<10} files={n:<5} {b/1e9:9.2f} GB")

print()
f2, t2 = measure("BAAI/IndustryCorpus2_finance_economics")
print("  sample:", [p for p, _ in f2[:4]])
print("  depth:", dict(collections.Counter(len(p.split('/')) for p, _ in f2)))
print("  totals by depth-1 dir:")
d = collections.defaultdict(lambda: [0, 0])
for p, s in f2:
    d[p.split("/")[0]][0] += 1; d[p.split("/")[0]][1] += s
for k, (n, b) in d.items():
    print(f"    {k:<10} files={n:<5} {b/1e9:8.2f} GB")
