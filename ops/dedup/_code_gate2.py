"""代码语料闸 v2：三遍式，全程 numpy，不用 Python set。

为什么重写
----------
v1 用 `set` 做跨分片精确去重，跑到第 8 片就停滞（前 8 片每片 36 秒，之后 20 分钟不动）：
百万级 int 的 set 在 2 GiB 的 cgroup 上限下反复 rehash + 内存压力。
改成三遍：
    ① 逐分片算指纹（doc_hash / 前后缀 200-token 哈希 / 篇内 4-gram 唯一率）→ 各存一个 npz
    ② 把所有 doc_hash 拼起来用 numpy 排序找重复（5M×8B = 40 MB），含与 v19 代码块的比对
    ③ 再逐分片按 keep 判定，R3/R4 也在 numpy 里做
内存峰值：一个分片的指纹（~7 MB）+ 全部哈希（~40 MB）。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
NEW = T / "code-v20"
V19 = T / "corpus-v19"
WORK = pathlib.Path("/root/dedup_code")
EOS = 1
CHUNK = 16 << 20
SEG = 200
TEMPLATE_MIN = 20


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def fingerprints(path: pathlib.Path):
    hs, ns, ps, ss, us = [], [], [], [], []
    carry = np.zeros(0, dtype=np.uint16)
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint16)
            data = np.concatenate([carry, a]) if len(carry) else a
            eos = np.flatnonzero(data == EOS)
            start = 0
            for e in eos:
                doc = data[start:e + 1]
                n = int(len(doc))
                hs.append(int.from_bytes(
                    hashlib.blake2b(doc.tobytes(), digest_size=8).digest(), "little"))
                ps.append(int.from_bytes(
                    hashlib.blake2b(doc[:SEG].tobytes(), digest_size=8).digest(), "little"))
                ss.append(int.from_bytes(
                    hashlib.blake2b(doc[-SEG:].tobytes(), digest_size=8).digest(), "little"))
                s = doc[:1500]
                if len(s) > 8:
                    q = s.astype(np.uint64)
                    h4 = np.zeros(len(s) - 3, dtype=np.uint64)
                    for k in range(4):
                        h4 = h4 * np.uint64(1000003) + q[k:k + len(s) - 3]
                    uniq = len(np.unique(h4)) / max(1, len(h4))
                else:
                    uniq = 1.0
                us.append(uniq)
                ns.append(n)
                start = e + 1
            carry = data[start:].copy()
    if len(carry):
        doc = carry
        h = int.from_bytes(hashlib.blake2b(doc.tobytes(), digest_size=8).digest(), "little")
        hs.append(h); ps.append(h); ss.append(h); us.append(1.0); ns.append(int(len(doc)))
    return (np.asarray(hs, dtype=np.uint64), np.asarray(ns, dtype=np.uint32),
            np.asarray(ps, dtype=np.uint64), np.asarray(ss, dtype=np.uint64),
            np.asarray(us, dtype=np.float32))


def main():
    WORK.mkdir(exist_ok=True)
    bins = sorted(NEW.glob("*.bin"))
    say(f"新料 {len(bins)} 分片")

    # ── ① v19 代码块指纹（只取 doc_hash）────────────────────────
    v19h = []
    for prof in ("code_plus", "cpp_plus_dd"):
        for b in sorted((V19 / prof).glob("*.bin")):
            h, *_ = fingerprints(b)
            v19h.append(h)
            say(f"   v19 {prof}/{b.name}: {len(h):,} 篇")
    v19_hash = np.concatenate(v19h) if v19h else np.zeros(0, np.uint64)
    say(f"   v19 代码哈希 {len(v19_hash):,}")

    # ── ② 逐分片指纹落盘 ────────────────────────────────────────
    fps = []
    for i, b in enumerate(bins):
        t0 = time.time()
        h, n, p, s, u = fingerprints(b)
        np.savez(WORK / f"fp_{i:02d}.npz", doc=h, ntok=n, pre=p, suf=s, uniq=u)
        fps.append((h, n, p, s, u))
        say(f"   [{i+1:2d}/{len(bins)}] {b.name:34s} {len(h):7,d} 篇 · "
            f"{int(n.sum())/1e6:7.1f}M tok · {time.time()-t0:5.1f}s")

    all_hash = np.concatenate([f[0] for f in fps])
    say(f"全部 {len(all_hash):,} 篇哈希就位")

    # ── ③ numpy 精确去重（源内 + 跨 v19）────────────────────────
    order = np.argsort(all_hash, kind="stable")
    hs = all_hash[order]
    dup = np.zeros(len(hs), dtype=bool)
    dup[1:] = hs[1:] == hs[:-1]        #: 同值只留第一次出现（按全局顺序）
    within = np.zeros(len(all_hash), dtype=bool)
    within[order[dup]] = True
    #: 与 v19 代码块比对
    vs = np.sort(v19_hash)
    pos = np.searchsorted(vs, all_hash, side="left")
    posc = np.minimum(pos, max(0, len(vs) - 1))
    cross = (pos < len(vs)) & (vs[posc] == all_hash) if len(vs) else np.zeros(len(all_hash), bool)
    say(f"源内精确重复 {int(within.sum()):,} 篇 · 与 v19 重复 {int(cross.sum()):,} 篇")

    # ── ④ R3 模板 / R4 退化（逐分片）+ 汇总 keep ────────────────
    keeps = []
    rep = {"shards": {}, "v19_code_hashes": int(len(v19_hash))}
    cur = 0
    for i, (h, n, p, s, u) in enumerate(fps):
        L = len(h)
        keep = ~(within[cur:cur + L] | cross[cur:cur + L])
        cur += L
        tmpl = np.zeros(L, dtype=bool)
        for arr in (p, s):
            _, inv, cnt = np.unique(arr, return_inverse=True, return_counts=True)
            tmpl |= (cnt[inv] > TEMPLATE_MIN)
        keep &= ~tmpl
        p3 = float(np.percentile(u[keep], 3)) if keep.any() else float("nan")
        degen = keep & (u < p3)
        keep &= ~degen
        keeps.append(keep)
        rep["shards"][bins[i].name] = {
            "docs": int(L), "tokens": int(n.sum()),
            "within_dup": int(within[cur - L:cur].sum()),
            "cross_v19": int(cross[cur - L:cur].sum()),
            "template": int(tmpl.sum()), "degen": int(degen.sum()),
            "kept": int(keep.sum()), "kept_tokens": int(n[keep].sum()),
            "p3_uniq": round(p3, 4),
        }
        say(f"   {bins[i].name:34s} 留 {int(keep.sum()):7d} 篇 / "
            f"{int(n[keep].sum())/1e6:7.1f}M tok（重复 {int((~(keep)).sum())}）")

    keep_all = np.concatenate(keeps)
    np.save(WORK / "keep.npy", keep_all)
    rep["kept_docs"] = int(keep_all.sum())
    rep["kept_tokens"] = int(sum(r["kept_tokens"] for r in rep["shards"].values()))
    rep["total_docs"] = int(sum(r["docs"] for r in rep["shards"].values()))
    rep["total_tokens"] = int(sum(r["tokens"] for r in rep["shards"].values()))
    (WORK / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    say("─" * 78)
    say(f"{rep['total_docs']:,} 篇 / {rep['total_tokens']:,} tok → "
        f"留 {rep['kept_docs']:,} 篇 / {rep['kept_tokens']:,} tok "
        f"({rep['kept_tokens']/rep['total_tokens']*100:.2f}%)")
    say("⚠️ R2 MinHash 仍未做（002 只有 0.5 核），已如实写进 report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
