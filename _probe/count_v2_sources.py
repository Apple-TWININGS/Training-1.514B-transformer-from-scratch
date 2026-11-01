import json, time, collections, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

REPO = "datasets/opencsg/chinese-fineweb-edu-v2"
N_FILES = 625
OUT = r"D:\my_projects\Training-a-transformer-from-scratch\_probe\v2_source_counts.json"

tls = threading.local()
def fs():
    if not hasattr(tls, "fs"):
        tls.fs = HfFileSystem()
    return tls.fs

def do(i):
    name = f"{REPO}/data/{i:05d}.parquet"
    for attempt in range(4):
        try:
            with fs().open(name, "rb") as f:
                md = pq.ParquetFile(f).metadata
                si = [md.row_group(0).column(j).path_in_schema for j in range(md.row_group(0).num_columns)].index("source")
                c = collections.Counter()
                mixed = 0
                nostats = 0
                for g in range(md.num_row_groups):
                    rg = md.row_group(g)
                    st = rg.column(si).statistics
                    if st is None or st.min is None:
                        nostats += rg.num_rows
                        continue
                    mn, mx = st.min, st.max
                    if mn == mx:
                        c[mn] += rg.num_rows
                    else:
                        mixed += rg.num_rows
                return (i, md.num_rows, md.num_row_groups, dict(c), mixed, nostats, None)
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(2 + attempt * 3)
    return (i, None, None, {}, 0, 0, last)

res = {}
errors = {}
t0 = time.time()
done = 0
with ThreadPoolExecutor(max_workers=24) as ex:
    futs = [ex.submit(do, i) for i in range(N_FILES)]
    for fut in as_completed(futs):
        i, nrows, nrg, c, mixed, nostats, err = fut.result()
        done += 1
        if err:
            errors[i] = err
        else:
            res[i] = {"num_rows": nrows, "num_row_groups": nrg, "counts": c, "mixed_rows": mixed, "nostats_rows": nostats}
        if done % 50 == 0:
            print(f"  {done}/{N_FILES} elapsed={time.time()-t0:.0f}s errors={len(errors)}", flush=True)

total = collections.Counter()
grand = 0
for i, d in res.items():
    grand += d["num_rows"]
    for k, v in d["counts"].items():
        total[k] += v

print(f"\nfiles ok={len(res)} errors={len(errors)} elapsed={time.time()-t0:.0f}s")
print(f"rows covered by single-source row groups: {sum(total.values())}")
print(f"grand num_rows (metadata): {grand}")
print("EXACT source distribution over all 625 files:")
for k, v in total.most_common():
    print(f"  {k:<18} {v:>12,}  {v/grand*100:6.3f}%")

mixed_all = sum(d["mixed_rows"] for d in res.values())
nostats_all = sum(d["nostats_rows"] for d in res.values())
print(f"mixed-source rows (min!=max): {mixed_all}")
print(f"rows missing stats: {nostats_all}")
print(f"errors: {json.dumps(errors)}")

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump({"files": res, "totals": dict(total), "grand_num_rows": grand,
               "mixed_rows": mixed_all, "nostats_rows": nostats_all,
               "errors": errors}, fh, ensure_ascii=False)
print("wrote", OUT)
