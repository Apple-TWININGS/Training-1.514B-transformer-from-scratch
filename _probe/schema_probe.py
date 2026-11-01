import sys, json
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

p = "datasets/codeparrot/github-code-clean/data/train-00000-of-00880.parquet"
print("PATH:", p)
fs = HfFileSystem()
with fs.open(p, "rb") as f:
    pf = pq.ParquetFile(f)
    print("=== schema_arrow ===")
    print(pf.schema_arrow)
    print("=== num_rows ===", pf.metadata.num_rows)
    print("=== num_row_groups ===", pf.metadata.num_row_groups)
    print("=== file size from metadata ===", pf.metadata.serialized_size)
