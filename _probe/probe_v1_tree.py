import json
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

fs = HfFileSystem()
REPO = "datasets/opencsg/chinese-fineweb-edu"

print("=== v1 top-level dirs ===")
for e in fs.ls(REPO, detail=True):
    if e["type"] == "directory":
        sub = fs.ls(e["name"], detail=True)
        files = [x for x in sub if x["name"].endswith((".parquet", ".jsonl", ".gz", ".json"))]
        tot = sum(x["size"] or 0 for x in files)
        n_subdir = len([x for x in sub if x["type"] == "directory"])
        print(f"  {e['name'].split('/')[-1]:<16} entries={len(sub):<5} subdirs={n_subdir:<4} datafiles={len(files):<5} bytes={tot:,}")
        for x in files[:2]:
            print(f"      e.g. {x['name'].split('/')[-1]} size={x['size']:,}")
        if n_subdir:
            print(f"      subdirs: {[x['name'].split('/')[-1] for x in sub if x['type']=='directory'][:20]}")

print()
print("=== v1 sample schemas ===")
for e in fs.ls(REPO, detail=True):
    if e["type"] != "directory":
        continue
    name = e["name"].split("/")[-1]
    sub = fs.ls(e["name"], detail=True)
    # find first parquet at any depth
    cands = []
    for x in sub:
        if x["type"] == "directory":
            cands += [y for y in fs.ls(x["name"], detail=True) if y["name"].endswith(".parquet")]
        elif x["name"].endswith(".parquet"):
            cands.append(x)
    if not cands:
        print(f"  {name}: NO parquet found; sample={[x['name'].split('/')[-1] for x in sub[:5]]}")
        continue
    c = sorted(cands, key=lambda z: z["name"])[0]
    with fs.open(c["name"], "rb") as f:
        pf = pq.ParquetFile(f)
        print(f"  {name}: file={c['name'].split('/')[-1]} size={c['size']:,} rows={pf.metadata.num_rows} rg={pf.metadata.num_row_groups}")
        print(f"     schema: {pf.schema_arrow.names}")
