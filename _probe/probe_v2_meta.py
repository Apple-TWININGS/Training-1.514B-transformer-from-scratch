import json, sys
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

fs = HfFileSystem()
REPO = "datasets/opencsg/chinese-fineweb-edu-v2"

for idx in ["00000", "00001"]:
    p = f"{REPO}/data/{idx}.parquet"
    info = fs.info(p)
    print(f"--- {idx}.parquet size={info.get('size')} ---")
    with fs.open(p, "rb") as f:
        pf = pq.ParquetFile(f)
        md = pf.metadata
        print("num_rows:", md.num_rows, "num_row_groups:", md.num_row_groups)
        print("schema:", pf.schema_arrow)
        for i in range(min(md.num_row_groups, 5)):
            rg = md.row_group(i)
            cols = {rg.column(j).path_in_schema: (rg.column(j).total_compressed_size, rg.column(j).num_values) for j in range(rg.num_columns)}
            print(f"  rg{i}: rows={rg.num_rows} cols={cols}")
        print("  total_row_groups:", md.num_row_groups)
