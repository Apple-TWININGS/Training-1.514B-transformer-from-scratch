# -*- coding: utf-8 -*-
"""语料去重 5 轮闸 · 第 1 趟：全库文档指纹（token 空间，不解码）

跑在 019（1007 GB 内存，1.6 核），数据从 b1b 用 ssh cat 流过来（实测 68 MB/s）。
产出 `/root/dedup15/sig.npz`：
    doc_hash  uint64  每篇 token 序列的 blake2b-64（精确重复用）
    minhash   uint32×32  每篇 token 16-gram 的 bottom-32（近似重复用）
    ntok      uint32  每篇 token 数（含 EOS）
    prof      uint16  来源 profile 编号
    file_no   uint16  来源文件编号
    byte_off  uint64  在该文件里的起始字节偏移（重建时按范围拷）
    prof_names / files  对应表

为什么在 token 空间做：交接文档实测「指纹 37.6 M tok/s，解码 385 ktok/s」。
16B token 解一遍要 11 小时，不解码只要 7 分钟。

用法：
    python _dedup_sig.py            # 全部 v15 + add-1026
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

B1B = "root@connect.nma1.seetacloud.com"
SSH = ["ssh", "-p", "20639", "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes", B1B]
OUT = pathlib.Path("/root/dedup15")
OUT.mkdir(parents=True, exist_ok=True)
CHUNK = 64 * 1024 * 1024
NGR = 16      # n-gram 长度
KMIN = 32     # minhash 条数
EOS = 1

#: 去重优先级：越靠前越「保」。同内容的副本，先出现的那份留下。
PRIORITY = ["v15", "add"]  # v15 先于 add-1026（add 是后补的）


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def list_files():
    """从 b1b 的 manifest 拿 profile→文件清单。"""
    cmd = SSH + ["bash -c 'cd /root/autodl-tmp && "
                 "python3 - <<PY\n"
                 "import json,glob,os\n"
                 "out=[]\n"
                 "m=json.load(open(\"corpus-v15/manifest.json\"))\n"
                 "for p in sorted(m[\"profiles\"]):\n"
                 "    for s in m[\"profiles\"][p][\"shards\"]:\n"
                 "        out.append([\"v15\",p,\"corpus-v15/\"+p+\"/\"+s[\"file\"]])\n"
                 "for d in sorted(glob.glob(\"corpus-add-1026/*\")):\n"
                 "    if not os.path.isdir(d): continue\n"
                 "    for b in sorted(glob.glob(d+\"/*.bin\")):\n"
                 "        out.append([\"add\",os.path.basename(d),os.path.relpath(b,\"/root/autodl-tmp\")])\n"
                 "print(json.dumps(out))\n"
                 "PY'"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise SystemExit("列文件失败: " + r.stderr[-500:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def grams_hash(tok: np.ndarray) -> np.ndarray:
    """16-gram 的多项式滚动哈希（uint64）。"""
    n = len(tok) - NGR + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    t = tok.astype(np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    for k in range(NGR):
        h = h * np.uint64(1000003) + t[k:k + n]
    return h


def read_stream(remote_path):
    """ssh cat 远程文件，按 EOS 切文档，逐篇 yield (tokens, byte_offset, nbytes)。"""
    p = subprocess.Popen(SSH + [f"cat /root/autodl-tmp/{remote_path}"],
                         stdout=subprocess.PIPE)
    carry = np.zeros(0, dtype=np.uint16)
    carry_off = 0
    off = 0
    while True:
        buf = p.stdout.read(CHUNK)
        if not buf:
            break
        a = np.frombuffer(buf, dtype=np.uint16)
        data = np.concatenate([carry, a]) if len(carry) else a
        base = carry_off
        eos_idx = np.flatnonzero(data == EOS)
        start = 0
        for e in eos_idx:
            doc = data[start:e + 1]
            yield doc, base + start * 2, len(doc) * 2
            start = e + 1
        carry = data[start:]
        carry_off = base + start * 2
        del data
    if len(carry):
        yield carry, carry_off, len(carry) * 2
    p.stdout.close()
    p.wait()


def main():
    files = list_files()
    lim = int(os.environ.get("SIG_LIMIT", "0"))
    if lim:
        files = files[:lim]
    say(f"文件 {len(files)} 个")
    prof_names = sorted({p for _, p, _ in files}, key=lambda p: (p not in ("skypile_019",), p))
    prof_idx = {p: i for i, p in enumerate(prof_names)}
    say(f"profile {len(prof_names)} 个")

    hashes, minhs, ntoks, profs, fno, boff = [], [], [], [], [], []
    t0 = time.time()
    total_tok = 0
    per_prof = {p: [0, 0] for p in prof_names}

    for fi, (src, prof, path) in enumerate(files):
        n_doc = 0
        for doc, off, nb in read_stream(path):
            h = hashlib.blake2b(doc.tobytes(), digest_size=8).digest()
            hashes.append(int.from_bytes(h, "little"))
            g = grams_hash(doc)
            if len(g) >= KMIN:
                mh = np.sort(np.partition(g, KMIN - 1)[:KMIN]).astype(np.uint32)
            else:
                mh = np.zeros(KMIN, dtype=np.uint32)
            minhs.append(mh)
            ntoks.append(len(doc))
            profs.append(prof_idx[prof])
            fno.append(fi)
            boff.append(off)
            total_tok += len(doc)
            n_doc += 1
            per_prof[prof][0] += 1
            per_prof[prof][1] += len(doc)
        say(f"  [{fi+1}/{len(files)}] {prof:14s} {path:40s} docs={n_doc:7d} "
            f"tok={per_prof[prof][1]/1e6:7.1f}M")

    say(f"总计 docs={len(hashes):,} tok={total_tok:,} 用时 {time.time()-t0:.0f}s")
    arr = dict(
        doc_hash=np.asarray(hashes, dtype=np.uint64),
        minhash=np.stack(minhs).astype(np.uint32) if minhs else np.zeros((0, KMIN), np.uint32),
        ntok=np.asarray(ntoks, dtype=np.uint32),
        prof=np.asarray(profs, dtype=np.uint16),
        file_no=np.asarray(fno, dtype=np.uint16),
        byte_off=np.asarray(boff, dtype=np.uint64),
    )
    np.savez_compressed(OUT / "sig.npz", **arr)
    (OUT / "meta.json").write_text(json.dumps({
        "files": files,
        "prof_names": prof_names,
        "per_prof": per_prof,
        "total_docs": len(hashes),
        "total_tokens": total_tok,
        "ngram": NGR, "kmin": KMIN,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"写完 {OUT}/sig.npz ({sum(a.nbytes for a in arr.values())/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
