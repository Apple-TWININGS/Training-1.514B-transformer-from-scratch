"""新料 × corpus-v18 交叉比对（轻量版，跑在 019）。

数据分工
--------
* 新料签名 `sig.npz`：019 上现算（112 核，2.33B token 几分钟）
* v18 精确哈希 `v18_hash.npz`：002 上算完（半核，~10 分钟），scp 过来
* v18 近似抽样 `v18_sample.npz`：1/64，用来估计「不完全相同但 J≥0.8」的那部分

判定
----
① 精确：新料的 doc_hash 在 v18 里出现过 → 删（这是最硬、也是同源重下的主要形态）
② 近似：新料 × v18(1/64 抽样) 分带 LSH → 估计 J
     est ≥ 0.90 → 视为近似重复，删
     est ∈ [0.70,0.90) → 记「未核带」，给区间而不是拍板
   因为 v18 只抽了 1/64，观察到的命中数要 ×64 才是总量估计（与 R5 残余率同一口径）
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, "/root/autodl-tmp")
import _dedup5 as D  # noqa: E402

WORK = pathlib.Path("/root/dedup5")
BANDS, ROWS, KMIN = D.BANDS, D.ROWS, D.KMIN
SHORT = D.NGR + D.KMIN - 1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def band_hashes(mh):
    P = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F),
         np.uint64(0x165667B19E3779F9))
    h = np.zeros((mh.shape[0], BANDS), dtype=np.uint64)
    for b in range(BANDS):
        band = mh[:, b * ROWS:(b + 1) * ROWS].astype(np.uint64)
        h[:, b] = ((band[:, 0] * P[0]) ^ (band[:, 1] * P[1]) ^ (band[:, 2] * P[2])
                   ^ band[:, 3])
    return h


def main():
    t0 = time.time()
    new = np.load(WORK / "sig.npz")
    n_dh = new["doc_hash"]; n_mh = new["minhash"]; n_nt = new["ntok"]
    n_meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    n_pn = n_meta["prof_names"]
    n_prof = np.load(WORK / "prof.npz")["prof"]
    keep = np.load(WORK / "keep.npy")
    n = len(n_dh)
    say(f"新料 {n:,} 篇 / {int(n_nt.sum()):,} token · rounds 后留 {int(keep.sum()):,} 篇")

    v = np.load(WORK / "v18_hash.npz")
    v_dh = v["doc_hash"]; v_nt = v["ntok"]; v_prof = v["prof"]
    s = np.load(WORK / "v18_sample.npz")
    s_mh = s["minhash"]; s_nt = s["ntok"]; s_prof = s["prof"]
    v_meta = json.loads((WORK / "v18_lite_meta.json").read_text(encoding="utf-8"))
    v_pn = v_meta["prof_names"]
    every = int(v_meta["sample_every"])
    say(f"v18 {len(v_dh):,} 篇 / {int(v_nt.sum()):,} token · 近似抽样 {len(s_mh):,} 篇(1/{every})")

    # ── ① 精确 ──────────────────────────────────────────────────
    order = np.argsort(v_dh, kind="stable")
    vs = v_dh[order]
    pos = np.searchsorted(vs, n_dh, side="left")
    posc = np.minimum(pos, len(vs) - 1)
    exact = (pos < len(vs)) & (vs[posc] == n_dh)
    v_idx = order[posc]
    say(f"① 精确命中 {int(exact.sum()):,} 篇 / {int(n_nt[exact].sum()):,} token")

    # ── ② 近似（v18 侧 1/64 抽样）────────────────────────────────
    n_long = n_nt >= SHORT
    s_long = s_nt >= SHORT
    n_m = np.flatnonzero(n_long & ~exact)
    s_m = np.flatnonzero(s_long)
    say(f"② LSH：新料 {len(n_m):,} 篇 × v18 抽样 {len(s_m):,} 篇")
    nh = band_hashes(n_mh[n_m])
    sh_ = band_hashes(s_mh[s_m])
    pairs = set()
    for b in range(BANDS):
        ob = np.argsort(sh_[:, b], kind="stable")
        sv = sh_[ob, b]
        p = np.searchsorted(sv, nh[:, b], side="left")
        pc = np.minimum(p, len(sv) - 1)
        hit = (p < len(sv)) & (sv[pc] == nh[:, b])
        for i in np.flatnonzero(hit):
            hv = nh[i, b]
            lo = int(np.searchsorted(sv, hv, side="left"))
            hi = int(np.searchsorted(sv, hv, side="right"))
            for j in range(lo, min(hi, lo + 16)):
                #: 定序存 (新料下标, v18抽样下标)，两个下标不同集合，绝不能按大小排
                pairs.add((int(n_m[i]), int(s_m[ob[j]])))
        say(f"   带 {b+1}/{BANDS} 命中 {int(hit.sum()):,} 篇 · 候选对 {len(pairs):,}")
    near90 = np.zeros(n, dtype=bool)
    gray = np.zeros(n, dtype=bool)
    for a, bb in pairs:
        if near90[a]:
            continue
        est = float(np.intersect1d(n_mh[a], s_mh[bb], assume_unique=False).size / KMIN)
        if est >= 0.90:
            near90[a] = True
        elif est >= 0.70:
            gray[a] = True
    say(f"② est≥0.90 {int(near90.sum()):,} 篇（×{every} ≈ {int(near90.sum())*every:,}）"
        f" · 未核带 {int(gray.sum()):,} 篇")

    # ── ③ 逐 profile ────────────────────────────────────────────
    drop = exact | near90
    cross_keep = keep & ~drop
    per = {}
    for i, prof in enumerate(n_pn):
        m = n_prof == i
        if not m.any():
            continue
        k = m & keep
        d = m & drop
        per[prof] = {
            "docs": int(m.sum()), "tokens": int(n_nt[m].sum()),
            "rounds_keep_docs": int(k.sum()), "rounds_keep_tokens": int(n_nt[k].sum()),
            "exact_docs": int((m & exact).sum()), "exact_tokens": int(n_nt[m & exact].sum()),
            "near90_docs": int((m & near90).sum()), "near90_tokens": int(n_nt[m & near90].sum()),
            "gray_docs": int((m & gray).sum()), "gray_tokens": int(n_nt[m & gray].sum()),
            "dup_tokens": int(n_nt[d].sum()),
            #: 分母用**该源总 token**，不是 rounds 之后剩下的 —— 否则 rounds 删得多的源
            #: 会出现 104%、106% 这种读数（rounds 删的与 cross 删的是两拨文档）
            "dup_share": round(float(n_nt[d].sum()) / max(1, int(n_nt[m].sum())), 6),
            "out_docs": int((m & cross_keep).sum()), "out_tokens": int(n_nt[m & cross_keep].sum()),
        }
    #: 精确重复落在 v18 的哪个 profile
    vshare = {}
    for i in np.flatnonzero(exact & keep):
        vp = v_pn[int(v_prof[v_idx[i]])]
        e = vshare.setdefault(vp, {"docs": 0, "tokens": 0})
        e["docs"] += 1; e["tokens"] += int(n_nt[i])
    vshare = dict(sorted(vshare.items(), key=lambda kv: -kv[1]["tokens"])[:15])

    report = {
        "new_docs": int(n), "new_tokens": int(n_nt.sum()),
        "rounds_keep_docs": int(keep.sum()), "rounds_keep_tokens": int(n_nt[keep].sum()),
        "exact_docs": int(exact.sum()), "exact_tokens": int(n_nt[exact].sum()),
        "near90_docs": int(near90.sum()), "near90_tokens": int(n_nt[near90].sum()),
        "near90_extrapolated_docs": int(near90.sum()) * every,
        "gray_docs": int(gray.sum()), "gray_tokens": int(n_nt[gray].sum()),
        "drop_docs": int(drop.sum()), "drop_tokens": int(n_nt[drop].sum()),
        "out_docs": int(cross_keep.sum()), "out_tokens": int(n_nt[cross_keep].sum()),
        "sample_every": every,
        "dup_from_v18_profile": vshare,
        "per_profile": per,
        "rule": "exact | est>=0.90 vs v18(1/64 sample)",
    }
    (WORK / "cross_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    np.save(WORK / "cross_keep.npy", cross_keep)
    np.save(WORK / "cross_drop.npy", drop)

    say("─" * 84)
    say(f"{'profile':16s}{'总token':>13s}{'v18重复':>13s}{'占比':>8s}{'未核带':>12s}{'进v19':>13s}")
    for prof, e in sorted(per.items(), key=lambda kv: -kv[1]["tokens"]):
        say(f"{prof:16s}{e['tokens']:>13,d}{e['dup_tokens']:>13,d}"
            f"{e['dup_share']*100:>7.2f}%{e['gray_tokens']:>12,d}{e['out_tokens']:>13,d}")
    say("─" * 84)
    say(f"新料 {int(n_nt.sum()):,} → 与 v18 重复 {int(n_nt[drop].sum()):,} "
        f"({int(n_nt[drop].sum())/max(1,int(n_nt.sum()))*100:.2f}%) → 可进 v19 "
        f"{int(n_nt[cross_keep].sum()):,} token / {int(cross_keep.sum()):,} 篇")
    if vshare:
        say("精确重复来自 v18 的：")
        for k, e in list(vshare.items())[:10]:
            say(f"   {k:18s} {e['tokens']:>13,d} token")
    say(f"耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
