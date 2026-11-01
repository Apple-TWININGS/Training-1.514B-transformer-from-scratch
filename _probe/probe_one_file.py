import time, collections
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

fs = HfFileSystem()
REPO = "datasets/opencsg/chinese-fineweb-edu-v2"
p = f"{REPO}/data/00000.parquet"

with fs.open(p, "rb") as f:
    pf = pq.ParquetFile(f)
    t0 = time.time()
    tbl = pf.read(columns=["source"])
    t1 = time.time()
    vals = tbl.column("source").to_pylist()
    print(f"read ALL row groups of source: {t1-t0:.1f}s rows={len(vals)}")
    c = collections.Counter(vals)
    print("distinct in file 00000:", len(c))
    for k, v in c.most_common():
        print(f"  {k!r}: {v}")
    # block structure: compress consecutive runs
    runs = []
    for v in vals:
        if runs and runs[-1][0] == v:
            runs[-1][1] += 1
        else:
            runs.append([v, 1])
    print("num contiguous runs:", len(runs))
    print("first 40 runs:", runs[:40])
    print("run length stats: min", min(r[1] for r in runs), "max", max(r[1] for r in runs))
