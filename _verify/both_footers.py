import os, traceback
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

REPOS = [
    ("codeparrot/github-code", "data/train-00000-of-01126.parquet"),
    ("codeparrot/github-code", "data/train-01125-of-01126.parquet"),
    ("codeparrot/github-code-clean", "data/train-00000-of-00880.parquet"),
    ("codeparrot/github-code-clean", "data/train-00448-of-00880.parquet"),
]

from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

fs = HfFileSystem()

for repo, fname in REPOS:
    print("=" * 72)
    print("REPO=%s  FILE=%s" % (repo, fname))
    print("=" * 72)
    try:
        with fs.open("datasets/%s/%s" % (repo, fname), "rb") as f:
            pf = pq.ParquetFile(f)
            md = pf.metadata
            print("schema_arrow:")
            print(pf.schema_arrow)
            print("num_rows=%d  num_row_groups=%d  num_columns=%d" % (md.num_rows, md.num_row_groups, md.num_columns))
            print("created_by=%r  format_version=%r" % (md.created_by, md.format_version))
            print("column -> physical_type:")
            for i in range(md.num_columns):
                c = md.row_group(0).column(i)
                print("  %-12s %-10s num_values=%d" % (c.path_in_schema, c.physical_type, c.num_values))
            t = pf.read_row_group(0)
            print("first row (code truncated to 120 chars):")
            d = t.slice(0, 1).to_pydict()
            for k, v in d.items():
                val = v[0]
                if isinstance(val, str) and len(val) > 120:
                    val = val[:120] + "...<truncated>"
                print("   %-11s = %r" % (k, val))
        print("RESULT: SUCCESS")
    except Exception:
        print("RESULT: FAILED")
        traceback.print_exc()
    print()
