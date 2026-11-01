import json, time, urllib.request, collections

def get(url):
    for a in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.load(r)
        except Exception as e:
            last = e
            time.sleep(2 + a * 3)
    raise last

def tree(repo):
    out, cursor = [], None
    while True:
        u = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true&expand=true&limit=1000"
        if cursor:
            u += f"&cursor={urllib.parse.quote(cursor)}"
        items = get(u)
        if not items:
            break
        out += items
        if len(items) < 1000:
            break
        cursor = items[-1].get("path")
        if not cursor:
            break
    return out

for repo in ["BAAI/IndustryCorpus2"]:
    items = tree(repo)
    files = [i for i in items if i.get("type") == "file" and i["path"].endswith(".parquet")]
    tot = sum(i.get("size") or 0 for i in files)
    print(f"{repo}: parquet_files={len(files)} total_bytes={tot:,} ({tot/1e12:.3f} TB)")
    shape = collections.Counter(len(i["path"].split("/")) for i in files)
    print("  path depth histogram:", dict(shape))
    ind = collections.Counter(i["path"].split("/")[0] for i in files if len(i["path"].split("/")) >= 3)
    print(f"  industries={len(ind)}")
    per = collections.defaultdict(int)
    perq = collections.defaultdict(int)
    for i in files:
        p = i["path"].split("/")
        if len(p) >= 4:
            per[p[0]] += i.get("size") or 0
            perq[(p[1], p[2])] += i.get("size") or 0
    for k, v in sorted(per.items(), key=lambda x: -x[1]):
        print(f"    {k:<58} {v/1e9:8.2f} GB")
    print("  lang/tier totals:")
    for k, v in sorted(perq.items(), key=lambda x: -x[1]):
        print(f"    {k[0]:<8} {k[1]:<8} {v/1e9:8.2f} GB")

print()
items = tree("BAAI/IndustryCorpus2_finance_economics")
files = [i for i in items if i.get("type") == "file" and i["path"].endswith(".parquet")]
print(f"finance_economics: files={len(files)} bytes={sum(i.get('size') or 0 for i in files):,}")
print("  sample paths:", [i["path"] for i in files[:3]])
print("  ALL top-level entries (incl dirs):", sorted({i['path'].split('/')[0] for i in items}))
