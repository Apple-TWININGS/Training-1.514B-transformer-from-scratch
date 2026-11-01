import json, collections, threading, time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfFileSystem
import pyarrow.parquet as pq

REPO = "datasets/opencsg/chinese-fineweb-edu-v2"
pass1 = json.load(open(r"D:\my_projects\Training-a-transformer-from-scratch\_probe\v2_source_counts.json", encoding="utf-8"))["files"]

tls = threading.local()
def fs():
    if not hasattr(tls, "fs"):
        tls.fs = HfFileSystem()
    return tls.fs

# exact per-file layout of file 00000, measured by reading the WHOLE source column
TEMPLATE_A = {"CCI3": 55991, "IndustryCorpus2": 76325, "MiChao": 6384, "WuDao": 13996,
              "TeleChat": 45425, "SkyPile": 31026, "wanjuan": 34572, "ChineseWebText": 36552}
TEMPLATE_B = dict(TEMPLATE_A); TEMPLATE_B["ChineseWebText"] = 36551

def exact_for_file(i):
    name = f"{REPO}/data/{i:05d}.parquet"
    with fs().open(name, "rb") as f:
        pf = pq.ParquetFile(f)
        md = pf.metadata
        names = [md.row_group(0).column(j).path_in_schema for j in range(md.row_group(0).num_columns)]
        si = names.index("source")
        c = collections.Counter()
        mixed = []
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            st = rg.column(si).statistics
            if st.min == st.max:
                c[st.min] += rg.num_rows
            else:
                mixed.append(g)
        for g in mixed:
            t = pf.read_row_group(g, columns=["source"])
            for v, n in collections.Counter(t.column("source").to_pylist()).items():
                c[v] += n
        return i, dict(c), len(mixed), md.num_rows

SAMPLE = [0, 1, 2, 50, 123, 200, 301, 377, 450, 512, 599, 624]
print("verifying full-layout hypothesis on a sample of files:\n")
t0 = time.time()
ok_a = ok_b = other = 0
with ThreadPoolExecutor(max_workers=12) as ex:
    for i, c, nmix, nrows in ex.map(exact_for_file, SAMPLE):
        a = (c == TEMPLATE_A); b = (c == TEMPLATE_B)
        tag = "TEMPLATE_A" if a else ("TEMPLATE_B" if b else "*** MISMATCH ***")
        if a: ok_a += 1
        elif b: ok_b += 1
        else: other += 1
        print(f"  file {i:05d} rows={nrows} mixed_rg={nmix} -> {tag}")
        if not (a or b):
            print("     got:", json.dumps(c, sort_keys=True))
            print("     expA:", json.dumps(TEMPLATE_A, sort_keys=True))
print(f"\nelapsed {time.time()-t0:.0f}s  A={ok_a} B={ok_b} mismatch={other}")

# arithmetic closure under the hypothesis
files1 = pass1
nA = sum(1 for v in files1.values() if v["num_rows"] == 300271)
nB = sum(1 for v in files1.values() if v["num_rows"] == 300270)
print(f"\nfiles with 300271 rows: {nA}; with 300270 rows: {nB}")
pred = collections.Counter()
for k in TEMPLATE_A:
    pred[k] = nA * TEMPLATE_A[k] + nB * TEMPLATE_B[k]
grand = sum(pred.values())
print(f"predicted grand total: {grand:,}  (actual metadata total: 187,668,844)")
for k, v in pred.most_common():
    print(f"  {k:<18} {v:>12,}  {v/187668844*100:7.4f}%")
