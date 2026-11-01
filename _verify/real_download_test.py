import os, time, traceback
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

print("python:", __import__("sys").version)
t0 = time.time()
try:
    from huggingface_hub import hf_hub_download
    print("hf_hub_download imported from huggingface_hub", __import__("huggingface_hub").__version__)
    path = hf_hub_download(
        repo_id="codeparrot/github-code-clean",
        filename="data/train-00000-of-00880.parquet",
        repo_type="dataset",
    )
    print("DOWNLOAD OK ->", path)
    print("size on disk:", os.path.getsize(path))
    print("elapsed sec: %.1f" % (time.time() - t0))

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    print("--- schema from the ACTUALLY DOWNLOADED shard ---")
    print(pf.schema_arrow)
    print("num_rows =", pf.metadata.num_rows)
    print("num_row_groups =", pf.metadata.num_row_groups)
except Exception:
    print("DOWNLOAD FAILED after %.1f sec" % (time.time() - t0))
    traceback.print_exc()
