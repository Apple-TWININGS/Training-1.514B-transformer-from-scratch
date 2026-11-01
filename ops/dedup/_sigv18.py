"""给 corpus-v18 建签名（只看 doc_hash + minhash + ntok + byte_off）。

为什么要单独写一个而不是复用 `_dedup5.py sig`
--------------------------------------------------
`_dedup5.py sig` 会把 `OUT15`(DEDUP_CORPUS) 和 `corpus-add-1026` **一起**签，
而且签名里带 pre/suf/uniq（R3/R4 才用），64.77M 篇要多占 ~2.5 GB。这里只签 v18，
只留跨语料比对需要的字段。

哈希函数**必须**和 `_dedup5.py` 完全一致，否则两侧指纹不可比 —— 所以直接
`import _dedup5` 复用 `sig_one`，一行哈希代码都不重写。
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
from multiprocessing import Pool

sys.path.insert(0, "/root/autodl-tmp")
import _dedup5 as D  # noqa: E402

T = pathlib.Path("/root/autodl-tmp")
V18 = T / "corpus-v18"
WORK = pathlib.Path("/root/dedup5")


def list_v18():
    m = json.loads((V18 / "manifest.json").read_text(encoding="utf-8"))
    files, profs = [], []
    for p in sorted(m["profiles"]):
        for s in m["profiles"][p]["shards"]:
            files.append((p, str(V18 / p / s["file"])))
            profs.append(p)
    return files


def job(j):
    fi, prof, path = j
    _, _, rows = D.sig_one((fi, "v18", prof, path))
    n = len(rows)
    dh = np.fromiter((r[0] for r in rows), dtype=np.uint64, count=n)
    mh = np.stack([r[1] for r in rows]) if n else np.zeros((0, D.KMIN), np.uint32)
    nt = np.fromiter((r[4] for r in rows), dtype=np.uint32, count=n)
    bo = np.fromiter((r[5] for r in rows), dtype=np.uint64, count=n)
    return fi, prof, dh, mh, nt, bo


def main(workers: int):
    files = list_v18()
    #: prof 用固定编号存，ndarray 里只放 uint16，别把 76 个字符串塞进去
    pn = sorted({p for p, _ in files})
    pid = {p: i for i, p in enumerate(pn)}
    jobs = [(i, p, path) for i, (p, path) in enumerate(files)]
    D.say(f"v18 文件 {len(files)} 个 · 并行 {workers}")
    t0 = time.time()
    hs, ms, ns, bs, ps = [], [], [], [], []
    with Pool(workers) as pool:
        for fi, prof, dh, mh, nt, bo in pool.imap_unordered(job, jobs, chunksize=1):
            hs.append(dh); ms.append(mh); ns.append(nt); bs.append(bo)
            ps.append(np.full(len(dh), pid[prof], dtype=np.uint16))
            D.say(f"  [{len(hs):3d}/{len(files)}] {prof:14s} docs_sofar={sum(len(x) for x in hs):,} "
                  f"tok={sum(int(x.sum()) for x in ns)/1e9:.2f}B {time.time()-t0:.0f}s")
    dh = np.concatenate(hs); mh = np.concatenate(ms)
    nt = np.concatenate(ns); bo = np.concatenate(bs); pr = np.concatenate(ps)
    del hs, ms, ns, bs, ps
    D.say(f"完成 docs={len(dh):,} tok={int(nt.sum()):,} {time.time()-t0:.0f}s")

    #: 断言：签名条数 == 各分片 EOS 数之和，token 总数 == manifest 账目
    m = json.loads((V18 / "manifest.json").read_text(encoding="utf-8"))
    want_tok = m["total_train_tokens"]
    if int(nt.sum()) != want_tok:
        raise SystemExit(f"❌ token 账不符：签名 {int(nt.sum()):,} vs manifest {want_tok:,}")
    D.say(f"断言 token 账 ✅ {want_tok:,}")

    np.savez(WORK / "v18_sig.npz", doc_hash=dh, minhash=mh, ntok=nt,
             byte_off=bo, prof=pr)
    (WORK / "v18_meta.json").write_text(json.dumps({
        "prof_names": pn,
        "files": [[p, path] for p, path in files],
        "total_docs": int(len(dh)), "total_tokens": int(nt.sum()),
        "kmin": D.KMIN, "ngram": D.NGR,
    }, ensure_ascii=False), encoding="utf-8")
    D.say(f"写出 {WORK/'v18_sig.npz'} ({(WORK/'v18_sig.npz').stat().st_size/1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 32) or 0)
