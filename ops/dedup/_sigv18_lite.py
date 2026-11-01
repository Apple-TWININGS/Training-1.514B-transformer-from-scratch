"""给 corpus-v18 做跨语料比对专用的轻量签名（**2 GiB 容器可用**）。

为什么是这个形态
----------------
002 的 cgroup 限额是 `0.5 核 / 2 GiB`（`memory.limit_in_bytes=2147483648`）。
第一版用 Python `list` 累加每篇的 int —— 每元素 ~32 字节，1300 万篇就 1.7 GB，
跑到第 9 个分片被 OOM killer 直接 SIGKILL（`oom_kill 2`）。所以这里：

* 标量用 `array.array`（8/4/2 字节，无对象头），不用 list[int]
* **每个分片写完就落盘**成 `v18_hash_<NN>.npz`，不跨分片累积
* MinHash 只做 1/64 抽样，且抽样结果按分片追加、最后一次性落盘

产出（/root/dedup5/）
    v18_hash_00.npz … v18_hash_82.npz   doc_hash / ntok / prof / byte_off
    v18_sample.npz                      1/64 抽样的 doc_hash / minhash / …

拼装交给 019（见 `_cross_v18_lite.py`），这台机器只负责算。
"""
from __future__ import annotations

import array
import hashlib
import json
import os
import pathlib
import resource
import sys
import time

import numpy as np

sys.path.insert(0, "/root/autodl-tmp")
import _dedup5 as D  # noqa: E402

T = pathlib.Path("/root/autodl-tmp")
V18 = T / "corpus-v18"
WORK = pathlib.Path("/root/dedup5")
SAMPLE_EVERY = 64
CHUNK = 32 * 1024 * 1024          #: 2 GiB 限额下别开 64 MB


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    m = json.loads((V18 / "manifest.json").read_text(encoding="utf-8"))
    pn = sorted(m["profiles"])
    pid = {p: i for i, p in enumerate(pn)}
    want_tok = m["total_train_tokens"]
    files = []
    for p in pn:
        for s in m["profiles"][p]["shards"]:
            files.append((p, str(V18 / p / s["file"])))
    say(f"v18 {len(pn)} profile · {len(files)} 分片 · 记账 {want_tok:,} token")

    s_h = array.array("Q"); s_mh = []; s_nt = array.array("I")
    s_pr = array.array("H"); s_bo = array.array("Q")
    total_docs = 0
    tok_sofar = 0
    t0 = time.time()

    for fi, (prof, path) in enumerate(files):
        h = array.array("Q"); nt = array.array("I")
        pr = array.array("H"); bo = array.array("Q")
        carry = np.zeros(0, dtype=np.uint16)
        carry_off = 0
        with open(path, "rb") as f:
            while True:
                buf = f.read(CHUNK)
                if not buf:
                    break
                a = np.frombuffer(buf, dtype=np.uint16)
                data = np.concatenate([carry, a]) if len(carry) else a
                eos = np.flatnonzero(data == D.EOS)
                start = 0
                for e in eos:
                    doc = data[start:e + 1]
                    n = int(e + 1 - start)
                    tok_sofar += n
                    hh = int.from_bytes(
                        hashlib.blake2b(doc.tobytes(), digest_size=8).digest(), "little")
                    h.append(hh); nt.append(n)
                    pr.append(pid[prof]); bo.append(carry_off + start * 2)
                    if (total_docs % SAMPLE_EVERY) == 0:
                        g = np.unique(D.grams_hash(doc))
                        if len(g) >= D.KMIN:
                            mh = np.sort(np.partition(g, D.KMIN - 1)[:D.KMIN]).astype(np.uint32)
                        else:
                            mh = np.zeros(D.KMIN, dtype=np.uint32)
                            mh[:len(g)] = np.sort(g)
                        s_h.append(hh); s_mh.append(mh); s_nt.append(n)
                        s_pr.append(pid[prof]); s_bo.append(carry_off + start * 2)
                    total_docs += 1
                    start = e + 1
                carry = data[start:].copy()
                carry_off = carry_off + start * 2
        out = WORK / f"v18_hash_{fi:02d}.npz"
        np.savez(out,
                 doc_hash=np.frombuffer(h, dtype=np.uint64).copy(),
                 ntok=np.frombuffer(nt, dtype=np.uint32).copy(),
                 prof=np.frombuffer(pr, dtype=np.uint16).copy(),
                 byte_off=np.frombuffer(bo, dtype=np.uint64).copy())
        say(f"  [{fi+1:2d}/{len(files)}] {prof:14s} {len(h):>10,d} 篇 → {out.name} "
            f"| 累计 {total_docs:,} 篇 {tok_sofar/1e9:.2f}B | RSS {rss_mb():.0f} MB "
            f"| {time.time()-t0:.0f}s")
        del h, nt, pr, bo

    say(f"分片完成 docs={total_docs:,} tok={tok_sofar:,}")
    if tok_sofar != want_tok:
        raise SystemExit(f"❌ token 账不符：实测 {tok_sofar:,} vs manifest {want_tok:,}")
    say(f"断言 token 账 ✅ {want_tok:,}")

    np.savez(WORK / "v18_sample.npz",
             doc_hash=np.asarray(s_h, dtype=np.uint64),
             minhash=np.stack(s_mh).astype(np.uint32) if s_mh else np.zeros((0, D.KMIN), np.uint32),
             ntok=np.asarray(s_nt, dtype=np.uint32),
             prof=np.asarray(s_pr, dtype=np.uint16),
             byte_off=np.asarray(s_bo, dtype=np.uint64))
    (WORK / "v18_lite_meta.json").write_text(json.dumps({
        "prof_names": pn,
        "files": [[p, path] for p, path in files],
        "n_hash_files": len(files),
        "total_docs": int(total_docs), "total_tokens": int(tok_sofar),
        "sample_every": SAMPLE_EVERY, "sample_docs": int(len(s_h)),
        "kmin": int(D.KMIN), "ngram": int(D.NGR),
    }, ensure_ascii=False), encoding="utf-8")
    say(f"抽样 {len(s_h):,} 篇 → v18_sample.npz · 峰值 RSS {rss_mb():.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
