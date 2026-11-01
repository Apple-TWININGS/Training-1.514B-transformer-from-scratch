"""v9 p6: corpus-v8 全部 53 profile 的 1/64 内容定址指纹 + 文档统计（残余率基线）。

与 p1 相同的哈希库，但按 v8 的实际文件（软链原样）逐个算。
输出 /root/autodl-tmp/_v9work/fp8/<profile>.npy + p6_stats.json
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/_v9work/code")
import v9lib as L

ROOT = "/root/autodl-tmp/corpus-v8"
OUT = "/root/autodl-tmp/_v9work/fp8"
SMASK = 63
os.makedirs(OUT, exist_ok=True)

man = json.load(open(os.path.join(ROOT, "manifest.json")))
prof = man["profiles"]
stats = {}
t_all = time.time()
for name in sorted(prof):
    t0 = time.time()
    fn = prof[name]["shards"][0]["file"]
    path = os.path.join(ROOT, name, fn)
    parts = []

    def cb(keep, tot, idx, parts=parts):
        parts.append(keep)

    nwin, nkept = L.xh64_stream(path, SMASK, cb)
    arr = np.concatenate(parts) if parts else np.empty(0, np.uint64)
    del parts[:]
    un = L.uniq(arr)
    del arr
    np.save(os.path.join(OUT, name + ".npy"), un)
    d = L.scan_docs(path)
    rec = dict(profile=name, path=path, tokens=d["tokens"], windows=nwin, kept=nkept,
               uniq=int(un.size), docs=d["eos"], empty_docs=d["empty_docs"],
               max_doc=d["max_doc"], tail_residual=d["tail_residual"],
               manifest_tokens=prof[name]["train_tokens"],
               secs=round(time.time() - t0, 1))
    stats[name] = rec
    print("%-16s tok=%12d uniq=%9d docs=%9d eos=%9d  %.1fs"
          % (name, d["tokens"], un.size, d["eos"], d["eos"], rec["secs"]), flush=True)
    del un

json.dump(stats, open(os.path.join(OUT, "p6_stats.json"), "w"), indent=1)
print("TOTAL profiles=%d tokens=%d uniq=%d docs=%d elapsed=%.0fs"
      % (len(stats), sum(s["tokens"] for s in stats.values()),
         sum(s["uniq"] for s in stats.values()), sum(s["docs"] for s in stats.values()),
         time.time() - t_all), flush=True)
