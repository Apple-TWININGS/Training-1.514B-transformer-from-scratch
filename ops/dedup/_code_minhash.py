"""代码语料的 R2 近似去重（跑在 019 的 112 核）。

为什么补这一步
--------------
v20 的代码只过了 R1（精确）+ R3（模板）+ R4（退化），唯独漏了 R2（MinHash 近似）。
理由写在 manifest 里：002 只有 0.5 核。现在 019 空着，把这块关上。

判定与 5 轮闸一致
----------------
    16-gram bottom-32 MinHash · LSH 8 带 × 4 行 · est = |交集|/32
    est ≥ 0.90 → 判重
    0.70 ≤ est < 0.90 → 灰带（本脚本只统计数量，不逐对回读：代码语料的近似重复
    主要来自同 repo 的轻微改写，灰带量小且不影响「留多少」的量级判断）

产出
----
/root/dedup_code/minhash.npz      每篇 minhash（5.08M × 32 × uint32 ≈ 650 MB）
/root/dedup_code/r2_report.json   候选对 / est 分布 / 预计删量
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, "/root/autodl-tmp")
import _dedup5 as D  # noqa: E402

T = pathlib.Path("/root/autodl-tmp")
NEW = T / "code-v20"
WORK = pathlib.Path("/root/dedup_code")
EOS = 1
CHUNK = 32 << 20
BANDS, ROWS, KMIN = D.BANDS, D.ROWS, D.KMIN
SHORT = D.NGR + D.KMIN - 1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def one(path):
    mhs, nts = [], []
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
                g = np.unique(D.grams_hash(doc))
                if len(g) >= KMIN:
                    mh = np.sort(np.partition(g, KMIN - 1)[:KMIN]).astype(np.uint32)
                elif len(g) > 0:
                    mh = np.zeros(KMIN, dtype=np.uint32)
                    mh[:len(g)] = np.sort(g)
                else:
                    mh = np.zeros(KMIN, dtype=np.uint32)
                mhs.append(mh)
                nts.append(n)
                start = e + 1
            carry = data[start:].copy()
    return np.stack(mhs) if mhs else np.zeros((0, KMIN), np.uint32), \
        np.asarray(nts, dtype=np.uint32)


def main():
    WORK.mkdir(exist_ok=True)
    bins = sorted(NEW.glob("*.bin"))
    say(f"{len(bins)} 分片 · 并行 24")
    t0 = time.time()
    parts = []
    with Pool(24) as pool:
        for i, (mh, nt) in enumerate(pool.imap(one, [str(b) for b in bins], chunksize=1)):
            parts.append((mh, nt))
            say(f"  [{i+1:2d}/{len(bins)}] {bins[i].name:34s} {len(mh):7,d} 篇 · "
                f"{int(nt.sum())/1e6:7.1f}M tok · {time.time()-t0:.0f}s")
    mhash = np.concatenate([p[0] for p in parts])
    ntok = np.concatenate([p[1] for p in parts])
    say(f"指纹完成 {len(mhash):,} 篇 · {int(ntok.sum()):,} tok · {time.time()-t0:.0f}s")
    np.savez(WORK / "minhash.npz", minhash=mhash, ntok=ntok)
    del parts

    #: 短文档的草图是补零的，全部相同 → 必须排除在 LSH 之外（5 轮闸踩过的坑）
    long_ = ntok >= SHORT
    idx = np.flatnonzero(long_)
    say(f"参与 LSH {len(idx):,} 篇（短文档 {int((~long_).sum()):,} 篇不参与）")
    m = mhash[idx]
    P = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F),
         np.uint64(0x165667B19E3779F9))
    pairs = set()
    for b in range(BANDS):
        band = m[:, b * ROWS:(b + 1) * ROWS].astype(np.uint64)
        hb = ((band[:, 0] * P[0]) ^ (band[:, 1] * P[1]) ^ (band[:, 2] * P[2]) ^ band[:, 3])
        order = np.argsort(hb, kind="stable")
        hs = hb[order]
        pos = np.flatnonzero(hs[1:] == hs[:-1])
        for k in pos[:300000]:
            a = int(idx[order[k]]); b2 = int(idx[order[k + 1]])
            pairs.add((a, b2) if a < b2 else (b2, a))
        say(f"  带 {b+1}/{BANDS} 同桶 {len(pos):,} · 候选累计 {len(pairs):,}")
        if len(pairs) >= 3_000_000:
            say("  候选到上限，停止加带")
            break

    drop = np.zeros(len(mhash), dtype=bool)
    gray = 0
    hist = {"ge090": 0, "070_090": 0, "lt070": 0}
    for a, b2 in pairs:
        if drop[a] or drop[b2]:
            continue
        est = float(np.intersect1d(mhash[a], mhash[b2], assume_unique=False).size / KMIN)
        if est >= 0.90:
            drop[b2] = True
            hist["ge090"] += 1
        elif est >= 0.70:
            gray += 1
            hist["070_090"] += 1
        else:
            hist["lt070"] += 1
    rep = {"docs": int(len(mhash)), "tokens": int(ntok.sum()),
           "lsh_docs": int(len(idx)), "short_excluded": int((~long_).sum()),
           "candidates": len(pairs), "est_hist": hist,
           "gray_pairs": gray, "drop_docs": int(drop.sum()),
           "drop_tokens": int(ntok[drop].sum()),
           "drop_rate": round(float(ntok[drop].sum()) / max(1, int(ntok.sum())), 6)}
    (WORK / "r2_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    np.save(WORK / "r2_drop.npy", drop)
    say("─" * 74)
    say(f"候选 {len(pairs):,} 对 · est≥0.90 {hist['ge090']:,} · 灰带 {gray:,} · "
        f"低相似 {hist['lt070']:,}")
    say(f"R2 判重 {int(drop.sum()):,} 篇 / {int(ntok[drop].sum())/1e6:.1f}M tok "
        f"（占 {rep['drop_rate']*100:.3f}%）")
    say(f"写出 {WORK/'r2_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
