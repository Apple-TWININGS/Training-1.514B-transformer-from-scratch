"""把 002 上分片算出的 v18_hash_*.npz 拼成一个数组（跑在 019，内存和核都够）。

002 是 `0.5 核 / 2 GiB` 的容器，只能分片算、分片落盘；拼装放 019 做。
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

WORK = pathlib.Path("<HOME>/dedup5")


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    meta = json.loads((WORK / "v18_lite_meta.json").read_text(encoding="utf-8"))
    n = int(meta["n_hash_files"])
    want_tok = int(meta["total_tokens"])
    want_docs = int(meta["total_docs"])
    dh, nt, pr, bo = [], [], [], []
    for i in range(n):
        p = WORK / f"v18_hash_{i:02d}.npz"
        if not p.exists():
            raise SystemExit(f"缺分片 {p}")
        z = np.load(p)
        dh.append(z["doc_hash"]); nt.append(z["ntok"])
        pr.append(z["prof"]); bo.append(z["byte_off"])
    doc_hash = np.concatenate(dh); ntok = np.concatenate(nt)
    prof = np.concatenate(pr); byte_off = np.concatenate(bo)
    del dh, nt, pr, bo
    got_tok = int(ntok.sum()); got_docs = len(doc_hash)
    say(f"拼装 {n} 分片 → docs={got_docs:,} tok={got_tok:,}")
    if got_docs != want_docs:
        raise SystemExit(f"❌ 篇数不符 {got_docs:,} vs {want_docs:,}")
    if got_tok != want_tok:
        raise SystemExit(f"❌ token 不符 {got_tok:,} vs {want_tok:,}")
    say("断言 篇数 + token 账 ✅")
    np.savez(WORK / "v18_hash.npz", doc_hash=doc_hash, ntok=ntok,
             prof=prof, byte_off=byte_off)
    say(f"写出 v18_hash.npz {(WORK/'v18_hash.npz').stat().st_size/1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
