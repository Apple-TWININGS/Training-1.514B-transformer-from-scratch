import json, time, collections, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

REPO = "datasets/opencsg/chinese-fineweb-edu-v2"
N_FILES = 625
OUT = r"D:\my_projects\Training-a-transformer-from-scratch\_probe\v2_source_counts_exact.json"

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
                pf = pq.ParquetFile(f)
                md = pf.metadata
                names = [md.row_group(0).column(j).path_in_schema for j in range(md.row_group(0).num_columns)]
                si = names.index("source")
                c = collections.Counter()
                mixed_rgs = []
                runs = []
                for g in range(md.num_row_groups):
                    rg = md.row_group(g)
                    st = rg.column(si).statistics
                    mn, mx = st.min, st.max
                    if mn == mx:
                        c[mn] += rg.num_rows
                        runs.append((mn, rg.num_rows, False))
                    else:
                        mixed_rgs.append(g)
                        runs.append((f"{mn}..{mx}", rg.num_rows, True))
                # resolve mixed row groups by reading just their source column
                for g in mixed_rgs:
                    t = pf.read_row_group(g, columns=["source"])
                    for v, n in collections.Counter(t.column("source").to_pylist()).items():
                        c[v] += n
                return (i, md.num_rows, md.num_row_groups, dict(c), len(mixed_rgs), runs, None)
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(2 + attempt * 3)
    return (i, None, None, {}, 0, [], last)

res, errors = {}, {}
t0 = time.time()
done = 0
with ThreadPoolExecutor(max_workers=64) as ex:
    futs = [ex.submit(do, i) for i in range(N_FILES)]
    for fut in as_completed(futs):
        i, nrows, nrg, c, nmix, runs, err = fut.result()
        done += 1
        if err:
            errors[i] = err
        else:
            res[i] = {"num_rows": nrows, "num_row_groups": nrg, "counts": c, "n_mixed_rg": nmix, "runs": runs}
        if done % 50 == 0:
            print(f"  {done}/{N_FILES} elapsed={time.time()-t0:.0f}s errors={len(errors)}", flush=True)

total = collections.Counter()
grand = 0
numsources = collections.Counter()
runorders = collections.Counter()
for i, d in res.items():
    grand += d["num_rows"]
    for k, v in d["counts"].items():
        total[k] += v
    numsources[len(d["counts"])] += 1
    if i == 0:
        print("file 00000 runs:", d["runs"])
    runorders[tuple(r[0] for r in d["runs"])] += 1

print(f"\nfiles ok={len(res)} errors={len(errors)} elapsed={time.time()-t0:.0f}s")
print(f"grand num_rows: {grand}  (sum of per-source counts: {sum(total.values())})")
print("\nEXACT source distribution:")
for k, v in total.most_common():
    print(f"  {k:<18} {v:>12,}  {v/grand*100:7.4f}%")
print(f"\ndistinct sources per file histogram: {dict(numsources)}")
print(f"total mixed row groups: {sum(d['n_mixed_rg'] for d in res.values())}")
print(f"distinct run-order patterns across 625 files: {len(runorders)}")
for order, cnt in runorders.most_common(3):
    print(f"   x{cnt}: {order}")

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump({"files": {str(k): v for k, v in res.items()}, "totals": dict(total),
               "grand_num_rows": grand, "errors": errors,
               "run_orders": {" | ".join(map(str, k)): v for k, v in runorders.items()}},
              fh, ensure_ascii=False)
print("wrote", OUT)
