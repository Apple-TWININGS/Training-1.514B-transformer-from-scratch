# -*- coding: utf-8 -*-
"""corpus-v18 = 对 v17 应用五轮闸的 keep 表（只重写**有删减**的 profile，其余硬链）

为什么不是全量重建：磁盘只剩 16G，全量要 41G。
  - 没删减的 profile → 直接硬链 v17 的文件（零拷贝）
  - 有删减的 → 按 keep 表把保留的文档拷出来（四断言）

同时给所有 profile 打 `cleaned: true`（都过了这一轮）。
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
V17 = T / "corpus-v17"
OUT = T / "corpus-v18"
WORK = pathlib.Path("/root/dedup5")
EOS = 1


def main():
    if OUT.exists():
        sys.exit("corpus-v18 已存在")
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    files = meta["files"]
    z = np.load(WORK / "sig.npz")
    fno = z["file_no"]
    boff = z["byte_off"]
    ntok = z["ntok"]
    keep = np.load(WORK / "keep.npy")
    m17 = json.loads((V17 / "manifest.json").read_text(encoding="utf-8"))

    OUT.mkdir()
    profiles = {}
    tot = 0
    for prof, info in sorted(m17["profiles"].items()):
        mine = [i for i, f in enumerate(files) if f[1] == prof]
        d = OUT / prof
        d.mkdir()
        shards = []
        ptok = 0
        for fi in mine:
            src = pathlib.Path(files[fi][2])
            sel = np.flatnonzero((fno == fi) & keep)
            n_all = int((fno == fi).sum())
            dst = d / src.name
            if len(sel) == n_all:
                os.link(src, dst)          #: 零删减 → 硬链
                t = src.stat().st_size // 2
                shards.append({"file": src.name, "tokens": t})
                ptok += t
                continue
            #: 有删减 → 重写
            tmp = d / (src.name + ".tmp")
            tok = ndoc = 0
            with open(tmp, "wb") as fo, open(src, "rb") as f:
                last = -1
                for i in sel:
                    off = int(boff[i]); nb = int(ntok[i]) * 2
                    if off != last:
                        f.seek(off)
                    buf = f.read(nb)
                    if len(buf) != nb:
                        sys.exit(f"读短 {src} off={off}")
                    fo.write(buf)
                    last = off + nb
                    tok += int(ntok[i]); ndoc += 1
                fo.flush(); os.fsync(fo.fileno())
            size = tmp.stat().st_size
            if size != tok * 2:
                sys.exit(f"断言1 {dst}")
            a = np.fromfile(tmp, dtype=np.uint16)
            if int(np.count_nonzero(a == EOS)) != ndoc:
                sys.exit(f"断言2 {dst}")
            if int(a[-1]) != EOS:
                sys.exit(f"断言3 {dst}")
            del a
            os.replace(tmp, dst)
            shards.append({"file": src.name, "tokens": tok, "docs": ndoc})
            ptok += tok
        profiles[prof] = {"train_tokens": ptok, "shards": shards,
                          "origin": info.get("origin", "corpus-v17"),
                          "cleaned": True}
        tot += ptok
        print(f"{prof:16s} {ptok/1e6:9.1f}M token · {len(shards)} shard", flush=True)

    payload = {
        "eos": 1, "vocab_size": 65536,
        "tokenizer": "/root/autodl-tmp/tokenizer65k/tokenizer.json",
        "corpus_version": "v18",
        "derived_from": "corpus-v17（五轮闸，R2 估计量已修）",
        "profiles": profiles,
        "total_train_tokens": tot,
        "total_bytes": tot * 2,
        "note": ("R2 估计量已按 B 审计修正（bottom-k 集合交集）；短文档门槛 64→47；"
                 "R4 只对新 profile 做。残余率 1/64 抽样见 /root/dedup5/residual.json。"
                 "**内容清洗（HTML/mojibake/JSON）仍未做**。"),
    }
    (OUT / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"v18: {len(profiles)} profile · {tot:,} token")


if __name__ == "__main__":
    main()
