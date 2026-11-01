import json, time, collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import fast_reader as FR

N = 625
OUT = r"D:\my_projects\Training-a-transformer-from-scratch\_probe\v2_source_exact_final.json"

def run(i):
    for attempt in range(4):
        try:
            FR.CDN.pop(i, None)   # force re-resolve if a signed url went stale
            FR.URLS.pop(i, None)
            return FR.exact_for_file(i) + (None,)
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(1 + attempt * 2)
    return (i, {}, 0, 0, last)

res, errors = {}, {}
t0 = time.time()
done = 0
with ThreadPoolExecutor(max_workers=64) as ex:
    futs = [ex.submit(run, i) for i in range(N)]
    for fut in as_completed(futs):
        i, c, nmix, nrows, err = fut.result()
        done += 1
        if err:
            errors[i] = err
        else:
            res[i] = {"num_rows": nrows, "counts": c, "n_mixed_rg": nmix}
        if done % 100 == 0:
            print(f"  {done}/{N} elapsed={time.time()-t0:.0f}s errors={len(errors)}", flush=True)

total = collections.Counter()
grand = 0
for d in res.values():
    grand += d["num_rows"]
    for k, v in d["counts"].items():
        total[k] += v

print(f"\nfiles ok={len(res)} errors={len(errors)} elapsed={time.time()-t0:.0f}s")
per_src_closed = collections.Counter()
sigs = collections.Counter()
for d in res.values():
    sigs[json.dumps(d["counts"], sort_keys=True)] += 1
print(f"grand num_rows={grand}  sum(counts)={sum(total.values())}")
print(f"distinct per-file exact signatures: {len(sigs)}")
print("\n===EXACT FINAL===")
for k, v in total.most_common():
    print(f"{k}\t{v}\t{v/grand*100:.4f}")
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump({"files": {str(k): v for k, v in res.items()}, "totals": dict(total),
               "grand_num_rows": grand, "errors": errors,
               "signatures": {k: v for k, v in sigs.items()}}, fh, ensure_ascii=False)
print("wrote", OUT)
