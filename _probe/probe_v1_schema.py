from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq, json

fs = HfFileSystem()

def inspect(repo, path=None):
    files = [f for f in fs.ls(f"datasets/{repo}", detail=True) if f["name"].endswith(".parquet")]
    print(f"=== {repo}: {len(files)} parquet at top level ===")
    if not files:
        return
    f0 = sorted(files, key=lambda x: x["name"])[0]
    print("  file:", f0["name"], "size:", f0["size"])
    with fs.open(f0["name"], "rb") as f:
        pf = pq.ParquetFile(f)
        print("  schema:", pf.schema_arrow)
        print("  num_rows:", pf.metadata.num_rows, "row_groups:", pf.metadata.num_row_groups)
        names = [pf.metadata.row_group(0).column(j).path_in_schema for j in range(pf.metadata.row_group(0).num_columns)]
        print("  cols:", names)
        for nm in names:
            si = names.index(nm)
            st = pf.metadata.row_group(0).column(si).statistics
            if st is not None:
                print(f"    stats[{nm}] min={st.min!r} max={st.max!r}")

inspect("opencsg/chinese-fineweb-edu")
print()
# v1 file listing
print("v1 tree:", [f["name"] for f in fs.ls("datasets/opencsg/chinese-fineweb-edu", detail=True)][:10])
print("v1 data dir:", [f["name"] for f in fs.ls("datasets/opencsg/chinese-fineweb-edu/data", detail=True)][:3])
