"""在 **019** 上把新料按 keep & cross_keep 切出来（重活放有卡的机器）。

为什么要拆成「019 切片 + 002 收文件」
------------------------------------
v19 = v18(41 GB, 在 002) + 新料(2.66 GB)。硬链必须与 v18 同一文件系统，所以
**目录只能在 002 上建**；但 002 只有 0.5 核 / 2 GiB，切 2.66 GB 又慢又容易 OOM。
所以：019（112 核 / 1 TB）负责按字节切分并做四断言，002 只负责硬链和写账。

产出
----
/root/autodl-tmp/v19_add/<源名>.bin      10 个分片，切好即带四断言
/root/autodl-tmp/v19_add/_slice.json     每个分片的篇数/字节/断言结果
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
WORK = pathlib.Path("/root/dedup5")
OUT = T / "v19_add"
EOS = 1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    z = np.load(WORK / "sig.npz")
    #: NpzFile 每次取键都重新解压，先落地
    file_no = z["file_no"]; byte_off = z["byte_off"]; ntok = z["ntok"]
    keep = np.load(WORK / "keep.npy")
    cross_keep = np.load(WORK / "cross_keep.npy")
    sel = keep & cross_keep
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    files = meta["files"]
    say(f"过闸 {int(sel.sum()):,} 篇 / {int(ntok[sel].sum()):,} token")

    out = {}
    tot = 0
    for fi, (src, prof, path) in enumerate(files):
        idx = np.flatnonzero((file_no == fi) & sel)
        if len(idx) == 0:
            say(f"  {prof:16s} 全删 → 不产出")
            out[prof] = {"docs": 0, "tokens": 0, "bytes": 0}
            continue
        dst = OUT / f"{prof}.bin"
        tmp = OUT / f"{prof}.bin.tmp"
        tok_sum = 0
        ndoc = 0
        with open(tmp, "wb") as fo, open(path, "rb") as f:
            last_end = -1
            for i in idx:
                off = int(byte_off[i]); nb = int(ntok[i]) * 2
                if off != last_end:
                    f.seek(off)
                buf = f.read(nb)
                if len(buf) != nb:
                    raise SystemExit(f"读短了 {path} off={off} need={nb} got={len(buf)}")
                fo.write(buf)
                last_end = off + nb
                tok_sum += int(ntok[i]); ndoc += 1
            fo.flush(); os.fsync(fo.fileno())
        size = tmp.stat().st_size
        if size != tok_sum * 2:
            raise SystemExit(f"❌ 断言1 {dst} size {size} != {tok_sum*2}")
        n_eos = 0
        last_tok = -1
        with open(tmp, "rb") as f:
            while True:
                buf = f.read(32 << 20)
                if not buf:
                    break
                a = np.frombuffer(buf, dtype=np.uint16)
                n_eos += int(np.count_nonzero(a == EOS))
                last_tok = int(a[-1])
        if n_eos != ndoc:
            raise SystemExit(f"❌ 断言2 {dst} EOS {n_eos} != {ndoc}")
        if last_tok != EOS:
            raise SystemExit(f"❌ 断言3 {dst} 末 token {last_tok}")
        os.replace(tmp, dst)
        out[prof] = {"docs": ndoc, "tokens": tok_sum, "bytes": size}
        tot += tok_sum
        say(f"  {prof:16s} {ndoc:8d} 篇 · {tok_sum/1e6:8.1f}M token · 四断言 ✅")
    (OUT / "_slice.json").write_text(json.dumps(
        {"total_tokens": tot, "total_bytes": tot * 2, "sources": out},
        ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"切片完成 {tot:,} token / {tot*2/1e9:.2f} GB → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
