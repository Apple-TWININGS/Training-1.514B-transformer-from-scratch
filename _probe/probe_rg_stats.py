import time, collections
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

fs = HfFileSystem()
REPO = "datasets/opencsg/chinese-fineweb-edu-v2"

with fs.open(f"{REPO}/data/00000.parquet", "rb") as f:
    pf = pq.ParquetFile(f)
    md = pf.metadata
    ncol = md.row_group(0).num_columns
    # find index of 'source'
    names = [md.row_group(0).column(j).path_in_schema for j in range(ncol)]
    print("row-group columns:", names)
    si = names.index("source")
    print("has_stats:", md.row_group(0).column(si).statistics is not None)
    t0 = time.time()
    for i in list(range(0, 12)) + [280, 290, 300]:
        st = md.row_group(i).column(si).statistics
        print(f"  rg{i} rows={md.row_group(i).num_rows} min={st.min!r} max={st.max!r} nulls={st.null_count} distinct={getattr(st,'distinct_count',None)}")
    print(f"footer-only elapsed: {time.time()-t0:.2f}s")
