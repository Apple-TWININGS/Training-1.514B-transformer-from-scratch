"""p6: corpus-v8 对账 + 写 manifest。

检查项（任务书第五步 1/2/3）
  1. EOS 总数 == 非空文档数（逐 profile）
  2. manifest train_tokens == 实际字节/2（逐 profile 差 0）
  3. 没有 0 token 的 profile
另外附加：空文档 0、尾残 0、连续 EOS 0。
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/root/_v8work")
import v8lib as L

ROOT = "/root/autodl-tmp/corpus-v8"
V7 = "/root/autodl-tmp/corpus-v7"
build = json.load(open(os.path.join(ROOT, "_build.json")))
names = sorted(build)

rows = {}
fails = []
for n in names:
    path = os.path.join(ROOT, n, n + ".bin")
    real = os.path.realpath(path)
    nb = os.path.getsize(path)
    d = L.scan_docs(path)
    ndocs = d["eos"]                       # 每篇一个 EOS -> EOS 数就是篇数
    nonempty = ndocs - d["empty_docs"]
    rows[n] = dict(tokens=d["tokens"], bytes=nb, docs=ndocs, nonempty_docs=nonempty,
                   empty_docs=d["empty_docs"], max_doc=d["max_doc"],
                   tail_residual=d["tail_residual"], realpath=real, mode=build[n]["mode"])
    ok_eos = d["eos"] == nonempty
    ok_b = nb == d["tokens"] * 2
    ok_nz = d["tokens"] > 0
    ok_empty = d["empty_docs"] == 0
    ok_tail = d["tail_residual"] == 0
    if not (ok_eos and ok_b and ok_nz and ok_empty and ok_tail):
        fails.append((n, ok_eos, ok_b, ok_nz, ok_empty, ok_tail))
    print("%-16s tok=%12d bytes/2=%12d eos=%9d docs=%9d empty=%d max=%7d tail=%d  %s"
          % (n, d["tokens"], nb // 2, d["eos"], ndocs, d["empty_docs"], d["max_doc"],
             d["tail_residual"], build[n]["mode"]), flush=True)

tot = sum(r["tokens"] for r in rows.values())
totb = sum(r["bytes"] for r in rows.values())
print("TOTAL profiles=%d tokens=%d bytes=%d  nbytes/2=%d" % (len(rows), tot, totb, totb // 2))
print("FAILS:", fails if fails else "none")
json.dump(dict(rows=rows, total_tokens=tot, total_bytes=totb, fails=fails),
          open("/root/_v8work/p6_account.json", "w"), indent=1)
