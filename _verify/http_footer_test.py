import sys, traceback, struct, json, urllib.request

SHARD = "data/train-00000-of-00880.parquet"
URL = "https://huggingface.co/datasets/codeparrot/github-code-clean/resolve/main/" + SHARD

print("=" * 70)
print("TEST C: per-column physical types via HfFileSystem footer")
print("=" * 70)
try:
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq
    fs = HfFileSystem()
    with fs.open("datasets/codeparrot/github-code-clean/" + SHARD, "rb") as f:
        pf = pq.ParquetFile(f)
        md = pf.metadata
        print("SHARD:", SHARD)
        print("num_rows=%d num_row_groups=%d num_columns=%d" % (md.num_rows, md.num_row_groups, md.num_columns))
        print("created_by=%r format_version=%r" % (md.created_by, md.format_version))
        for i in range(md.num_columns):
            c = md.row_group(0).column(i)
            print("  [%d] path_in_schema=%r physical_type=%r num_values=%d total_compressed_size=%d"
                  % (i, c.path_in_schema, c.physical_type, c.num_values, c.total_compressed_size))
        print()
        print("--- arrow schema field types ---")
        for fld in pf.schema_arrow:
            print("  %-12s %s  nullable=%s" % (fld.name, fld.type, fld.nullable))
    print("TEST C RESULT: SUCCESS")
except Exception:
    print("TEST C RESULT: FAILED")
    traceback.print_exc()

print()
print("=" * 70)
print("TEST D: RAW HTTP - download ONLY the parquet footer via Range requests")
print("=" * 70)
try:
    # 1. HEAD for content-length
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req) as r:
        print("HEAD status:", r.status)
        print("Content-Length:", r.headers.get("Content-Length"))
        print("Accept-Ranges:", r.headers.get("Accept-Ranges"))
        print("ETag:", r.headers.get("ETag"))
        print("x-linked-size:", r.headers.get("x-linked-size"))
        total = int(r.headers.get("Content-Length"))

    # 2. last 8 bytes -> footer length (4 bytes LE) + magic 'PAR1'
    req = urllib.request.Request(URL, headers={"Range": "bytes=%d-%d" % (total - 8, total - 1)})
    with urllib.request.urlopen(req) as r:
        print("range status:", r.status)
        tail = r.read()
    print("last 8 bytes hex:", tail.hex())
    footer_len = struct.unpack("<I", tail[0:4])[0]
    print("footer_len (bytes, LE uint32) =", footer_len)
    print("trailing magic =", tail[4:8], "(expect b'PAR1')")

    # 3. fetch footer bytes
    start = total - 8 - footer_len
    req = urllib.request.Request(URL, headers={"Range": "bytes=%d-%d" % (start, total - 9)})
    with urllib.request.urlopen(req) as r:
        foot = r.read()
    print("footer bytes fetched:", len(foot))
    print("header (4 bytes hex):", foot[0:4].hex())

    # 4. parse metadata from footer bytes using pyarrow's thrift reader
    import pyarrow.parquet as pq
    import pyarrow as pa
    from pyarrow import BufferReader
    # Build a synthetic minimal parquet file: header + footer + (len + magic)
    fake = b"PAR1" + foot + struct.pack("<I", footer_len) + b"PAR1"
    print("synthetic file size:", len(fake), "vs real file:", total)
    br = pa.BufferReader(fake)
    pf = pq.ParquetFile(br)
    print("--- PARSED FROM FOOTER ONLY ---")
    print("schema_arrow:")
    print(pf.schema_arrow)
    print("num_rows =", pf.metadata.num_rows)
    print("num_row_groups =", pf.metadata.num_row_groups)
    print("num_columns =", pf.metadata.num_columns)
    print()
    print("bytes actually transferred (2 Range GETs, excl. HEAD):",
          8 + len(foot), "of", total, "= %.6f%%" % (100.0 * (8 + len(foot)) / total))
    print("TEST D RESULT: SUCCESS - full schema read over HTTP with only footer bytes")
except Exception:
    print("TEST D RESULT: FAILED")
    traceback.print_exc()
