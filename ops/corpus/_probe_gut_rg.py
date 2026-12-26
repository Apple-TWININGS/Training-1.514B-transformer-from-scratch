"""看 Gutenberg parquet 的 row group 解压后体积，判断 002 上能不能装下。"""
from __future__ import annotations

import glob

import pyarrow.parquet as pq

files = sorted(glob.glob("<HOME>/gutenberg_hf/**/*.parquet", recursive=True))
print(f"{len(files)} 个文件")
mx = 0.0
for f in files:
    pf = pq.ParquetFile(f)
    m = pf.metadata
    sizes = []
    for i in range(m.num_row_groups):
        rg = m.row_group(i)
        tot = sum(rg.column(j).total_uncompressed_size for j in range(rg.num_columns))
        sizes.append(tot / 1e6)
    mx = max(mx, max(sizes))
    if f == files[0] or max(sizes) > 900:
        print(f"{f.split('/')[-1]}: rows={m.num_rows} rg={len(sizes)} "
              f"每rg解压={['%.0f' % s for s in sizes]} MB")
print(f"最大 row group 解压后 = {mx/1000:.2f} GB")

try:
    import duckdb

    print("duckdb", duckdb.__version__, "已装")
except ImportError as e:
    print("duckdb 未装:", e)
