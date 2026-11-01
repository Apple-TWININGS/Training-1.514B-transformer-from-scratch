"""单 profile 篇级哈希（每次只处理一个 profile，进程退出即回收内存）。

002 只有 2 GiB 且要顺序读 66 GB，累积式做法会 OOM（连试两次都死在第 4–5 个 profile）。
这里把「一个 profile」做成一个独立进程，由外层 shell 循环调用 —— 内存不谈回收，
进程直接退出。

    python _hash_one.py <profile>
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import time
from array import array

import numpy as np

T = pathlib.Path("/root/autodl-tmp/corpus-v20")
WORK = pathlib.Path("/root/xdedup")
WORK.mkdir(exist_ok=True)
EOS = 1
CHUNK = 8 << 20


def main() -> int:
    prof = sys.argv[1]
    bins = sorted((T / prof).glob("*.bin"))
    if not bins:
        print(f"{prof}: 没有分片")
        return 0
    hbuf, nbuf = array("Q"), array("I")     #: 8 字节 / 4 字节，比 Python int 省 28 倍
    t0 = time.time()
    ntok = 0
    for b in bins:
        carry = np.zeros(0, dtype=np.uint16)
        with open(b, "rb") as f:
            fd = f.fileno()
            off = 0
            while True:
                buf = f.read(CHUNK)
                if not buf:
                    break
                off += len(buf)
                if hasattr(os, "posix_fadvise"):
                    try:
                        os.posix_fadvise(fd, 0, off, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                a = np.frombuffer(buf, dtype=np.uint16)
                data = np.concatenate([carry, a]) if len(carry) else a
                eos = np.flatnonzero(data == EOS)
                start = 0
                for e in eos:
                    doc = data[start:e + 1]
                    hbuf.append(int.from_bytes(
                        hashlib.blake2b(doc.tobytes(), digest_size=8).digest(), "little"))
                    nbuf.append(len(doc))
                    start = e + 1
                carry = data[start:].copy()
                ntok += int(off // 2)
        if len(carry):
            doc = carry
            hbuf.append(int.from_bytes(
                hashlib.blake2b(doc.tobytes(), digest_size=8).digest(), "little"))
            nbuf.append(len(doc))

    h = np.frombuffer(hbuf, dtype=np.uint64).copy()
    n = np.frombuffer(nbuf, dtype=np.uint32).copy()
    np.save(WORK / f"{prof}.npy", h)
    np.save(WORK / f"{prof}.ntok.npy", n)
    meta = {"profile": prof, "docs": int(len(h)), "tokens": int(n.sum()),
            "sec": round(time.time() - t0, 1)}
    (WORK / f"{prof}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"{prof}: {len(h):,} 篇 / {int(n.sum()):,} tok / {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
