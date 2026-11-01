"""跨 profile 精确去重（篇级 blake2b-64）——为 v21 产出删除清单。

为什么用篇级精确哈希而不是 MinHash
----------------------------------
审计发现跨 profile 8-gram 唯一率只有 0.9068（9.3% 重复），最大嫌疑是
`skypile_worker`(5.57B) 与 `skypile_019`(5.55B) —— 同一批语料在两台机器上分别
切片入库。这种「整篇重复」正是精确哈希能一把抓住的，比 MinHash 便宜一个量级。

内存策略（002 只有 2 GiB）
--------------------------
33B token ≈ 4700 万篇 → Python dict 要 3–4 GB，必然 OOM。改成：
    ① 逐 profile 算篇哈希 → 落盘 npz（uint64/篇）
    ② 把全部哈希拼成一个数组（4700 万 × 8 B = 376 MB）+ 一个 profile 编号数组
    ③ 按哈希排序 → 同一组里出现多个 profile 的，非首个一律判重
峰值内存 ≈ 500 MB。

判重口径
--------
· 同 profile 内重复：也扔掉（v18/v19 理论上已去掉，这里当兜底）
· 跨 profile 重复：**保留 profile 名排序靠前的那一份**（确定性，可复现）
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import pathlib
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp/corpus-v20")
WORK = pathlib.Path("/root/xdedup")
WORK.mkdir(exist_ok=True)
EOS = 1
CHUNK = 32 << 20


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def doc_hashes(path: pathlib.Path):
    """流式切篇，返回 (hash 数组, token 数数组)。

    ⚠️ 读完每块立刻 `fadvise(DONTNEED)` 把页缓存丢掉 —— 002 的 2 GiB 限额**包含页缓存**，
    顺序读 66 GB 会把它顶满然后 OOM（这一坑在代码语料闸上已经踩过一次）。
    """
    hs, ns = [], []
    carry = np.zeros(0, dtype=np.uint16)
    with open(path, "rb") as f:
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
                hs.append(int.from_bytes(
                    hashlib.blake2b(doc.tobytes(), digest_size=8).digest(), "little"))
                ns.append(len(doc))
                start = e + 1
            carry = data[start:].copy()
    if len(carry):
        doc = carry
        hs.append(int.from_bytes(hashlib.blake2b(doc.tobytes(), digest_size=8).digest(),
                                 "little"))
        ns.append(len(doc))
    return (np.asarray(hs, dtype=np.uint64), np.asarray(ns, dtype=np.uint32))


def main():
    man = json.loads((T / "manifest.json").read_text(encoding="utf-8"))
    profs = sorted(man["profiles"])
    say(f"v20：{len(profs)} 个 profile")

    # ── ① 逐 profile 算哈希 ────────────────────────────────────
    t0 = time.time()
    all_h, all_p, all_off = [], [], {}
    total_docs = 0
    for i, prof in enumerate(profs):
        bins = sorted((T / prof).glob("*.bin"))
        if not bins:
            continue
        hs, ns = [], []
        for b in bins:
            h, n = doc_hashes(b)
            hs.append(h); ns.append(n)
        h = np.concatenate(hs) if hs else np.zeros(0, np.uint64)
        n = np.concatenate(ns) if ns else np.zeros(0, np.uint32)
        np.savez(WORK / f"{prof}.npz", h=h, n=n)
        all_off[prof] = (total_docs, int(n.sum()))
        total_docs += len(h)
        say(f"  [{i+1:2d}/{len(profs)}] {prof:22s} {len(h):8,d} 篇 · {int(n.sum())/1e9:6.2f}B tok · "
            f"{time.time()-t0:.0f}s")
        del hs, ns, h, n

    say(f"哈希完成：{total_docs:,} 篇 · {time.time()-t0:.0f}s")

    # ── ② 排序找跨 profile 重复 ────────────────────────────────
    H = np.zeros(total_docs, dtype=np.uint64)
    P = np.zeros(total_docs, dtype=np.int16)
    pos = 0
    prof_list = [p for p in profs if p in all_off]
    for idx, prof in enumerate(prof_list):
        z = np.load(WORK / f"{prof}.npz")
        h = z["h"]
        H[pos:pos + len(h)] = h
        P[pos:pos + len(h)] = idx
        pos += len(h)
    say(f"拼装完成 {pos:,} 篇 · 排序中…")

    order = np.argsort(H, kind="stable")
    Hs = H[order]
    Ps = P[order]
    #: 同一哈希的组里，第一个出现的保留；后面出现的都判重
    dup = np.zeros(len(Hs), dtype=bool)
    same = Hs[1:] == Hs[:-1]
    dup[1:] = same
    #: 统计跨 profile 的组数
    cross_pairs = {}
    i = 0
    n = len(Hs)
    while i < n:
        j = i + 1
        while j < n and Hs[j] == Hs[i]:
            j += 1
        if j - i > 1:
            ps = sorted({int(x) for x in Ps[i:j]})
            if len(ps) > 1:
                key = "|".join(prof_list[x] for x in ps[:3])
                cross_pairs[key] = cross_pairs.get(key, 0) + (j - i - 1)
        i = j
    say(f"重复篇 {int(dup.sum()):,} / {n:,}（{dup.sum()/max(1,n)*100:.2f}%）")

    # ── ③ 按 profile 汇总删除清单 ──────────────────────────────
    drop_map = {}
    dup_global = order[dup]          #: 被判定为「后来的重复」的全局下标
    for g in dup_global:
        prof = prof_list[int(P[g])]
        drop_map.setdefault(prof, []).append(int(g))
    report = {"version": "v20", "total_docs": int(n),
              "dup_docs": int(dup.sum()),
              "dup_pct": round(float(dup.sum()) / max(1, n) * 100, 3),
              "cross_pairs_top": sorted(cross_pairs.items(), key=lambda kv: -kv[1])[:15],
              "per_profile": {p: {"docs": int(all_off[p][0]), "drop": len(v)}
                              for p, v in drop_map.items()}}
    (WORK / "xdrop.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    np.save(WORK / "dup_global.npy", dup_global)
    say("─" * 78)
    say(f"删除 {int(dup.sum()):,} 篇 → 清单 {WORK/'xdrop.json'}")
    say("跨 profile 重复最多的组合：")
    for k, v in report["cross_pairs_top"][:8]:
        say(f"   {k}  →  {v:,} 篇")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
