"""新料 × corpus-v18 交叉比对。

为什么必须单独做
----------------
`_dedup5.py rounds` 只在**签名集合内部**去重。新料里 `math_web` / `math_web2`
（v17 已并进 v18）、`math_numina`（v18 已有 0.36B 同源）都可能在 v18 里**已经存在**，
集合内去重看不见这件事。直接并进 v19 就会把 v18 的 21.65B 变成「22.9B 里有 1.3B
是重复」—— 之后所有 epoch 数、Chinchilla 比例都会算错。

判定规则与 `rounds` 一致，只是对手换成 v18：
    精确 doc_hash 命中          → 删
    MinHash 估计 est ≥ 0.90     → 删
    0.70 ≤ est < 0.90 灰带      → 回读原文精确算 J，J ≥ 0.80 → 删
    短文档（ntok < 47）不参与 LSH，只受精确命中约束

输出
----
/root/dedup5/cross_keep.npy   bool[n_new]，True = 该篇可以进 v19
/root/dedup5/cross_report.json 逐 profile 的重复量、重复来自 v18 的哪个 profile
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
J_THRESH = D.J_THRESH
SHORT = D.NGR + D.KMIN - 1          #: 47：草图合法门槛，短于此的文档 minhash 是补零的
PAIR_CAP = 5_000_000


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def band_hashes(mh: np.ndarray) -> np.ndarray:
    """和 rounds 里一模一样的带状哈希，不能改，否则和 rounds 的召回不可比。"""
    P = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F),
         np.uint64(0x165667B19E3779F9))
    h = np.zeros((mh.shape[0], BANDS), dtype=np.uint64)
    for b in range(BANDS):
        band = mh[:, b * ROWS:(b + 1) * ROWS].astype(np.uint64)
        h[:, b] = ((band[:, 0] * P[0]) ^ (band[:, 1] * P[1]) ^ (band[:, 2] * P[2])
                   ^ band[:, 3])
    return h


def exact_j(pa, oa, na, pb, ob, nb):
    with open(pa, "rb") as f:
        f.seek(oa)
        A = np.frombuffer(f.read(na * 2), dtype=np.uint16)
    with open(pb, "rb") as f:
        f.seek(ob)
        B = np.frombuffer(f.read(nb * 2), dtype=np.uint16)
    ga = set(D.grams_hash(A).tolist())
    gb = set(D.grams_hash(B).tolist())
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def main():
    t0 = time.time()
    new = np.load(WORK / "sig.npz")
    n_dh = new["doc_hash"]; n_mh = new["minhash"]
    n_nt = new["ntok"]; n_fo = new["file_no"]; n_bo = new["byte_off"]
    n_meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    n_files = n_meta["files"]                       # [[src, prof, path], ...]
    n_pn = n_meta["prof_names"]
    n_prof = np.load(WORK / "prof.npz")["prof"]
    keep = np.load(WORK / "keep.npy")
    n = len(n_dh)
    say(f"新料 {n:,} 篇 · {int(n_nt.sum()):,} token · rounds 后保留 {int(keep.sum()):,} 篇")

    v = np.load(WORK / "v18_sig.npz")
    v_dh = v["doc_hash"]; v_mh = v["minhash"]; v_nt = v["ntok"]
    v_bo = v["byte_off"]; v_prof = v["prof"]
    v_meta = json.loads((WORK / "v18_meta.json").read_text(encoding="utf-8"))
    v_files = v_meta["files"]                       # [[prof, path], ...]
    v_pn = v_meta["prof_names"]
    nv = len(v_dh)
    say(f"v18 {nv:,} 篇 · {int(v_nt.sum()):,} token")

    # ── ① 精确：doc_hash 是否在 v18 里 ────────────────────────────
    order = np.argsort(v_dh, kind="stable")
    vs = v_dh[order]
    pos = np.searchsorted(vs, n_dh, side="left")
    pos_c = np.minimum(pos, nv - 1)
    exact = (pos < nv) & (vs[pos_c] == n_dh)
    v_idx = order[pos_c]                            # 命中时对应的 v18 下标
    ex_docs = int(exact.sum()); ex_tok = int(n_nt[exact].sum())
    say(f"① 精确命中 {ex_docs:,} 篇 / {ex_tok:,} token "
        f"({ex_tok/max(1,int(n_nt.sum()))*100:.2f}% of new)")

    # ── ② 近似：分带 LSH，新料查 v18 ─────────────────────────────
    n_long = n_nt >= SHORT
    v_long = v_nt >= SHORT
    n_m = np.flatnonzero(n_long & ~exact)           #: 已被精确命中的不必再比
    v_m = np.flatnonzero(v_long)
    say(f"② LSH：新料参与 {len(n_m):,} 篇（短文档 {int((~n_long).sum()):,} 篇只受精确约束）"
        f" · v18 参与 {len(v_m):,} 篇")
    nh = band_hashes(n_mh[n_m])
    vh = band_hashes(v_mh[v_m])
    pairs = set()
    for b in range(BANDS):
        ob = np.argsort(vh[:, b], kind="stable")
        sv = vh[ob, b]
        p = np.searchsorted(sv, nh[:, b], side="left")
        p_c = np.minimum(p, len(sv) - 1)
        hit = (p < len(sv)) & (sv[p_c] == nh[:, b])
        for i in np.flatnonzero(hit):
            hv = nh[i, b]
            lo = int(np.searchsorted(sv, hv, side="left"))
            hi = int(np.searchsorted(sv, hv, side="right"))
            for j in range(lo, min(hi, lo + 32)):    #: 同带最多取 32 个对手
                #: ⚠️ 必须**定序**存 (新料下标, v18 下标)。曾经写过
                #: `(a, bb) if a < bb else (bb, a)` —— 两个下标来自不同集合，
                #: 按大小排会把「新料第 7 篇」和「v18 第 7 篇」搞混，之后回读原文
                #: 全是错的文档，而且不会报错。
                pairs.add((int(n_m[i]), int(v_m[ob[j]])))
            if len(pairs) >= PAIR_CAP:
                break
        say(f"   带 {b+1}/{BANDS} 命中新料 {int(hit.sum()):,} 篇 · 候选对累计 {len(pairs):,}")
        if len(pairs) >= PAIR_CAP:
            say("   ⚠️ 候选对到上限，后续带跳过")
            break
    say(f"② 候选对 {len(pairs):,}")

    near_drop = np.zeros(n, dtype=bool)
    gray = []
    gray_best = {}
    for a, bb in pairs:
        if near_drop[a]:
            continue
        est = float(np.intersect1d(n_mh[a], v_mh[bb], assume_unique=False).size / KMIN)
        if est < 0.70:
            continue
        if est >= 0.90:
            near_drop[a] = True
        else:
            gray.append((a, bb))
            gray_best[a] = max(gray_best.get(a, 0.0), est)
    say(f"② est≥0.90 直接删 {int(near_drop.sum()):,} 篇 · 灰带 {len(gray):,} 对 "
        f"（{len(gray_best):,} 篇待精核）")

    # ── ③ 灰带回读精核 ────────────────────────────────────────────
    gray_true = 0
    if gray:
        seen = {}
        for a, bb in sorted(gray, key=lambda x: -gray_best.get(x[0], 0)):
            if near_drop[a]:
                continue
            if a not in seen:
                src, prof, path = n_files[int(n_fo[a])]
                seen[a] = (path, int(n_bo[a]), int(n_nt[a]))
            vprof, vpath = v_files[int(v_prof[bb])]
            j = exact_j(seen[a][0], seen[a][1], seen[a][2],
                        vpath, int(v_bo[bb]), int(v_nt[bb]))
            if j >= J_THRESH:
                near_drop[a] = True
                gray_true += 1
    say(f"③ 灰带确认为真重复 {gray_true:,} 篇 · 近似总计删 {int(near_drop.sum()):,} 篇")

    # ── ④ 逐 profile 报告 ─────────────────────────────────────────
    drop = exact | near_drop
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
            "kept_by_rounds": int(k.sum()), "kept_by_rounds_tokens": int(n_nt[k].sum()),
            "dup_docs": int(d.sum()), "dup_tokens": int(n_nt[d].sum()),
            "dup_exact_docs": int((m & exact).sum()), "dup_exact_tokens": int(n_nt[m & exact].sum()),
            "dup_near_docs": int((m & near_drop).sum()), "dup_near_tokens": int(n_nt[m & near_drop].sum()),
            "out_docs": int((m & cross_keep).sum()), "out_tokens": int(n_nt[m & cross_keep].sum()),
            "share_dup_of_kept": round(float(n_nt[m & drop].sum()) / max(1, int(n_nt[k].sum())), 6),
        }
    #: 精确命中落在 v18 的哪个 profile 里（讲清楚「重复来自哪」）
    vshare = {}
    for i in np.flatnonzero(exact & keep):
        vp = v_pn[int(v_prof[v_idx[i]])]
        e = vshare.setdefault(vp, {"docs": 0, "tokens": 0})
        e["docs"] += 1
        e["tokens"] += int(n_nt[i])
    vshare = dict(sorted(vshare.items(), key=lambda kv: -kv[1]["tokens"])[:15])

    report = {
        "new_docs": int(n), "new_tokens": int(n_nt.sum()),
        "new_kept_by_rounds_docs": int(keep.sum()),
        "new_kept_by_rounds_tokens": int(n_nt[keep].sum()),
        "exact": {"docs": ex_docs, "tokens": ex_tok},
        "near": {"pairs": len(pairs), "gray_pairs": len(gray), "gray_true_docs": gray_true,
                 "dropped_docs": int(near_drop.sum()),
                 "dropped_tokens": int(n_nt[near_drop].sum())},
        "short_docs_no_lsh": int((~n_long).sum()),
        "total_dropped_docs": int(drop.sum()), "total_dropped_tokens": int(n_nt[drop].sum()),
        "out_docs": int(cross_keep.sum()), "out_tokens": int(n_nt[cross_keep].sum()),
        "dup_from_v18_profile": vshare,
        "per_profile": per,
        "rule": f"exact | est>=0.90 | gray(0.70-0.90) exact J>={J_THRESH}",
        "lsh": f"{BANDS}x{ROWS}, k={KMIN}, short<{SHORT}",
    }
    (WORK / "cross_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    np.save(WORK / "cross_keep.npy", cross_keep)
    np.save(WORK / "cross_drop.npy", drop)

    say("─" * 78)
    say(f"{'profile':16s}{'总 token':>14s}{'与v18重复':>14s}{'重复率':>8s}{'进 v19':>14s}")
    for prof, e in sorted(per.items(), key=lambda kv: -kv[1]["tokens"]):
        say(f"{prof:16s}{e['tokens']:>14,d}{e['dup_tokens']:>14,d}"
            f"{e['share_dup_of_kept']*100:>7.2f}%{e['out_tokens']:>14,d}")
    say("─" * 78)
    say(f"新料 {int(n_nt.sum()):,} → 与 v18 重复 {int(n_nt[drop].sum()):,} "
        f"({int(n_nt[drop].sum())/max(1,int(n_nt.sum()))*100:.2f}%) → 可进 v19 "
        f"{int(n_nt[cross_keep].sum()):,} token / {int(cross_keep.sum()):,} 篇")
    if vshare:
        say("精确重复来自 v18 的：")
        for k, e in list(vshare.items())[:10]:
            say(f"   {k:18s} {e['tokens']:>14,d} token")
    say(f"耗时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
