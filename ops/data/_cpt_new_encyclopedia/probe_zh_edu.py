# -*- coding: utf-8 -*-
"""Probe chinese-fineweb-edu-v2 parquet shard: schema, counts, sample rows, column stats."""
import sys, json, time
import pyarrow.parquet as pq

p = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/new_src/zh_edu_v2/00000.parquet"
pf = pq.ParquetFile(p)
print("FILE", p)
print("rows", pf.metadata.num_rows, "row_groups", pf.metadata.num_row_groups)
print("schema:", pf.schema_arrow)
names = pf.schema_arrow.names
print("names:", names)
for i in range(pf.metadata.num_row_groups):
    rg = pf.metadata.row_group(i)
    print(" rg", i, "rows", rg.num_rows, "bytes", rg.total_byte_size)
# sample rows
t = pf.read_row_group(0).slice(0, 5)
for r in t.to_pylist():
    out = {}
    for k, v in r.items():
        if isinstance(v, str):
            out[k] = v[:500]
        else:
            out[k] = v
    print("---- row:", json.dumps(out, ensure_ascii=False)[:1500])
