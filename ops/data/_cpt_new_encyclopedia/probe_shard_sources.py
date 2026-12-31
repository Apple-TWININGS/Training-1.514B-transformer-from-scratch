import pyarrow.parquet as pq, collections
for p in ["/root/autodl-tmp/new_src/zh_edu_v2/00000.parquet", "/root/autodl-tmp/new_src/zh_edu_v2/00001.parquet"]:
    pf = pq.ParquetFile(p)
    print("=====", p, "rows", pf.metadata.num_rows, "rg", pf.metadata.num_row_groups)
    i = 0; out = []
    while i < pf.metadata.num_row_groups:
        t = pf.read_row_group(i, columns=["source", "__index__"])
        c = collections.Counter(t.column(0).to_pylist())
        idx = (t.column(1)[0].as_py(), t.column(1)[-1].as_py())
        out.append((i, c.most_common(4), idx))
        i += max(1, pf.metadata.num_row_groups // 15)
    for o in out: print(" ", o)
    # overall
    allc = collections.Counter()
    for b in pf.iter_batches(batch_size=65536, columns=["source"]):
        allc.update(b.column(0).to_pylist())
    print("  overall:", allc.most_common(10))
