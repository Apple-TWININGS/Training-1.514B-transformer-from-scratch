import sys, traceback, json

print("python:", sys.version)
print("executable:", sys.executable)
try:
    import pyarrow
    print("pyarrow:", pyarrow.__version__)
except Exception:
    traceback.print_exc()
try:
    import huggingface_hub
    print("huggingface_hub:", huggingface_hub.__version__)
except Exception:
    traceback.print_exc()

print()
print("=" * 70)
print("TEST A: HfFileSystem handle -> pq.ParquetFile (FOOTER ONLY over HTTP)")
print("=" * 70)
try:
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    fs = HfFileSystem()
    p = "datasets/codeparrot/github-code-clean/data/train-00000-of-00880.parquet"
    print("opening:", p)
    print("fs type:", type(fs))
    with fs.open(p, "rb") as f:
        print("handle type:", type(f))
        pf = pq.ParquetFile(f)
        print("--- pf.schema_arrow ---")
        print(pf.schema_arrow)
        print("--- schema_arrow str (exact) ---")
        print(str(pf.schema_arrow))
        print("num_rows     =", pf.metadata.num_rows)
        print("num_row_groups =", pf.metadata.num_row_groups)
        print("num_columns  =", pf.metadata.num_columns)
        print("created_by   =", pf.metadata.created_by)
        print("format_version =", pf.metadata.format_version)
        print()
        print("--- per-column metadata (name / physical_type / logical_type / num_values) ---")
        md = pf.metadata
        for i in range(md.num_columns):
            c = md.row_group(0).column(i)
            print("  [%d] path_in_schema=%r physical_type=%r logical_type=%r num_values=%d total_compressed_size=%d"
                  % (i, c.path_in_schema, c.physical_type, c.logical_type, c.num_values, c.total_compressed_size))
        print()
        print("--- row group 0 total_byte_size / num_rows ---")
        rg = md.row_group(0)
        print("  num_rows=%d total_byte_size=%d" % (rg.num_rows, rg.total_byte_size))
        print("  total rowgroups:", md.num_row_groups)
        print("  sum of rowgroup num_rows:", sum(md.row_group(g).num_rows for g in range(md.num_row_groups)))
        print()
        print("TEST A RESULT: SUCCESS - footer-only read over HfFileSystem WORKED")
except Exception:
    print("TEST A RESULT: FAILED")
    traceback.print_exc()

print()
print("=" * 70)
print("TEST B: read a tiny slice of actual data (first 2 rows) via HfFileSystem")
print("=" * 70)
try:
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    fs = HfFileSystem()
    p = "datasets/codeparrot/github-code-clean/data/train-00000-of-00880.parquet"
    with fs.open(p, "rb") as f:
        pf = pq.ParquetFile(f)
        t = pf.read_row_group(0)
        print("full row-group 0 column names:", t.column_names)
        print("num_rows in rg0:", t.num_rows)
        # only print small string columns to avoid dumping huge code blobs
        sub = t.select(["repo_name", "path", "language", "license", "size"]).slice(0, 3)
        print("--- first 3 rows, all columns except 'code' ---")
        print(sub.to_pydict())
        codecol = t.column("code").slice(0, 1).to_pylist()
        print("--- first row 'code' first 200 chars ---")
        print(repr(codecol[0][:200]))
    print("TEST B RESULT: SUCCESS")
except Exception:
    print("TEST B RESULT: FAILED")
    traceback.print_exc()
