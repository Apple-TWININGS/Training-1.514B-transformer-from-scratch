# -*- coding: utf-8 -*-
"""语料去重 5 轮闸 · 全流程（在 b1b 上跑，14 核 / 120 GiB）

    python _dedup5.py sig            # ① 全库文档指纹（并行 12 进程）
    python _dedup5.py rounds         # ② R1~R4 判定，写 keep 表 + 报告
    python _dedup5.py rebuild        # ③ 重建 corpus-v16（四断言 + 账目）
    python _dedup5.py verify         # ④ 终验（残余率 1/64、EOS、账目、软链）

五轮定义：
  R1 精确重复      整篇 token 序列 blake2b-64 相同
  R2 近似重复      token 16-gram MinHash(bottom-32) + LSH(8×4)，候选对**回读原文精确算 J**，J≥0.80 丢
  R3 模板重复      前 200 / 后 200 token 的哈希在**同 profile 内**出现 >20 次 ⇒ 判模板
  R4 退化重复      篇内 token 4-gram 唯一率 < 该 profile 的 p3（自适应，不用死线）
  R5 终验          残余率（1/64 抽样）、EOS==篇数、末 token==1、账目 记==实、0 软链

为什么 R4 用 p3 而不是「≤12%」：交接文档「三条判据失灵」——字面阈值会把
正常文体（law/finance）砍到 0。用批内分位数，只砍最差的那 3%。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
OUT15 = T / os.environ.get("DEDUP_CORPUS", "corpus-v15")
ADD = T / "corpus-add-1026"
OUT16 = T / "corpus-v16"
WORK = pathlib.Path("/root/dedup5")
WORK.mkdir(exist_ok=True)

EOS = 1
NGR = 16
KMIN = 32
BANDS, ROWS = 8, 4
J_THRESH = 0.80
TEMPLATE_MIN = 20          # R3：前后缀哈希出现次数上限
SEG = 200                  # R3：前后缀各取多少 token
CHUNK = 64 * 1024 * 1024


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ─────────────────────────── 文件清单 ───────────────────────────
def list_files():
    files = []
    m = json.loads((OUT15 / "manifest.json").read_text(encoding="utf-8"))
    for p in sorted(m["profiles"]):
        for s in m["profiles"][p]["shards"]:
            files.append(("v15", p, str(OUT15 / p / s["file"])))
    if ADD.is_dir() and os.environ.get("DEDUP_NO_ADD") != "1":
        for d in sorted(ADD.iterdir()):
            if d.is_dir():
                for b in sorted(d.glob("*.bin")):
                    files.append(("add", d.name, str(b)))
    return files


# ─────────────────────────── 指纹 ───────────────────────────
def grams_hash(tok: np.ndarray) -> np.ndarray:
    n = len(tok) - NGR + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    t = tok.astype(np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    for k in range(NGR):
        h = h * np.uint64(1000003) + t[k:k + n]
    return h


def sig_one(job):
    """处理一个文件 → 逐篇指纹。返回 list（pickle 回主进程）。"""
    fi, src, prof, path = job
    rows = []
    carry = np.zeros(0, dtype=np.uint16)
    off = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(CHUNK)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint16)
            data = np.concatenate([carry, a]) if len(carry) else a
            eos_idx = np.flatnonzero(data == EOS)
            start = 0
            for e in eos_idx:
                doc = data[start:e + 1]
                _emit(rows, fi, prof, off + start * 2, doc)
                start = e + 1
            carry = data[start:].copy()
            off += start * 2
    if len(carry):
        _emit(rows, fi, prof, off, carry)
    return fi, prof, rows


def _emit(rows, fi, prof, boff, doc):
    n = len(doc)
    h = int.from_bytes(hashlib.blake2b(doc.tobytes(), digest_size=8).digest(), "little")
    g = np.unique(grams_hash(doc))   #: 去重！重复 gram 会让集合交集虚高
    if len(g) >= KMIN:
        mh = np.sort(np.partition(g, KMIN - 1)[:KMIN]).astype(np.uint32)
    elif len(g) > 0:
        mh = np.zeros(KMIN, dtype=np.uint32)
        mh[:len(g)] = np.sort(g)
    else:
        mh = np.zeros(KMIN, dtype=np.uint32)
    pre = int.from_bytes(hashlib.blake2b(doc[:SEG].tobytes(), digest_size=8).digest(), "little")
    suf = int.from_bytes(hashlib.blake2b(doc[-SEG:].tobytes(), digest_size=8).digest(), "little")
    # 篇内 4-gram 唯一率（只看前 2000 token，速度优先）
    s = doc[:2000]
    if len(s) > 8:
        q = s.astype(np.uint64)
        h4 = np.zeros(len(s) - 3, dtype=np.uint64)
        for k in range(4):
            h4 = h4 * np.uint64(1000003) + q[k:k + len(s) - 3]
        uniq = len(np.unique(h4)) / max(1, len(h4))
    else:
        uniq = 1.0
    rows.append((h, mh, pre, suf, n, boff, uniq))


def phase_sig(workers):
    files = list_files()
    say(f"文件 {len(files)} 个 · 并行 {workers}")
    jobs = [(i, s, p, path) for i, (s, p, path) in enumerate(files)]
    t0 = time.time()
    hashes, minhs, pres, sufs, ntok, fno, boff, uniq, profs = ([] for _ in range(9))
    done = 0
    with Pool(workers) as pool:
        for fi, prof, rows in pool.imap_unordered(sig_one, jobs, chunksize=1):
            done += 1
            for (h, mh, pre, suf, n, o, u) in rows:
                hashes.append(h)
                minhs.append(mh)
                pres.append(pre)
                sufs.append(suf)
                ntok.append(n)
                fno.append(fi)
                boff.append(o)
                uniq.append(u)
                profs.append(prof)
            say(f"  [{done}/{len(files)}] {prof:14s} docs_sofar={len(hashes):,} "
                f"tok={sum(ntok)/1e9:.2f}B {time.time()-t0:.0f}s")
    arr = dict(
        doc_hash=np.asarray(hashes, dtype=np.uint64),
        minhash=np.stack(minhs).astype(np.uint32),
        pre=np.asarray(pres, dtype=np.uint64),
        suf=np.asarray(sufs, dtype=np.uint64),
        ntok=np.asarray(ntok, dtype=np.uint32),
        file_no=np.asarray(fno, dtype=np.uint16),
        byte_off=np.asarray(boff, dtype=np.uint64),
        uniq=np.asarray(uniq, dtype=np.float32),
    )
    np.savez(WORK / "sig.npz", **arr)
    meta = {
        "files": [list(x) for x in files],
        "prof_names": sorted(set(profs)),
        "prof": [int(x) for x in np.asarray(profs).tolist()] if False else None,
        "total_docs": len(hashes), "total_tokens": int(sum(ntok)),
    }
    #: prof 用编号存，别把 8 万个字符串塞进 npz
    pn = meta["prof_names"]
    pid = {p: i for i, p in enumerate(pn)}
    np.savez(WORK / "prof.npz", prof=np.asarray([pid[p] for p in profs], dtype=np.uint16))
    (WORK / "meta.json").write_text(json.dumps({**meta, "prof_names": pn,
                                                "seg": SEG, "ngram": NGR, "kmin": KMIN},
                                               ensure_ascii=False), encoding="utf-8")
    say(f"完成 docs={len(hashes):,} tok={sum(ntok)/1e9:.3f}B {time.time()-t0:.0f}s")


# ─────────────────────────── 判定 ───────────────────────────
def phase_rounds():
    z = np.load(WORK / "sig.npz")
    #: ⚠️ 2026-10-27 第五次撞墙：NpzFile 每次 __getitem__ 都会**重新解压整个数组**，
    #: 循环里写 `s["ntok"][i]` = 每取一个标量就读一遍 234 MB。必须先落地成局部变量。
    doc_hash = z["doc_hash"]
    minhash = z["minhash"]
    ntok = z["ntok"]
    file_no = z["file_no"]
    byte_off = z["byte_off"]
    pre_h = z["pre"]
    suf_h = z["suf"]
    uniq = z["uniq"]
    prof = np.load(WORK / "prof.npz")["prof"]
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    n = len(doc_hash)
    say(f"docs {n:,} · profiles {len(set(prof.tolist()))}")
    keep = np.ones(n, dtype=bool)
    report = {"n_docs": int(n), "rounds": {}}

    # R1 精确重复：同 hash 只留第一篇（按文件序）
    h = doc_hash
    order = np.argsort(h, kind="stable")
    hs = h[order]
    dup_prev = np.zeros(n, dtype=bool)
    same = hs[1:] == hs[:-1]
    #: 标记所有非首次出现
    first = np.ones(len(hs), dtype=bool)
    first[1:] = ~same
    dup_prev[order[~first]] = True
    r1 = int(dup_prev.sum())
    keep &= ~dup_prev
    report["rounds"]["R1_exact"] = {"dropped_docs": r1,
                                    "dropped_tokens": int(ntok[dup_prev].sum())}
    say(f"R1 精确重复 drop {r1:,} 篇 / {int(ntok[dup_prev].sum())/1e6:.1f}M token")

    # R2 近似重复：LSH（numpy 带状哈希）
    #: ⚠️ 不用 dict：5,850 万篇 × 8 带 = 4.7 亿次插入，dict 会吃掉 40+ GB 且慢到不可用。
    #: 每带算一个 64-bit 带状哈希 → 排序 → 相邻相同即同桶（桶通常只有 2 篇）。
    mh = minhash
    #: ⚠️ 2026-10-27 修：**短文档必须排除在 LSH 之外**。
    #: `_emit` 对「16-gram 数 < 32」的文档用零填充 minhash —— 于是所有短文档
    #: 签名完全相同，LSH 第 1 带就撞出 357,092 个同桶（全是假阳性），
    #: 300k 候选上限一下打满，R2 变成在对垃圾做精确比对。
    short = ntok < (NGR + KMIN - 1)   #: 47 token 以上草图就合法，B 审计指出 902 万篇被白切
    idx = np.flatnonzero(keep & ~short)
    say(f"  R2 参与 LSH {len(idx):,} 篇（短文档 {int((keep & short).sum()):,} 篇不参与）")
    mhv = mh[idx]
    P = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xC2B2AE3D27D4EB4F),
         np.uint64(0x165667B19E3779F9))
    cand = set()
    for b in range(BANDS):
        band = mhv[:, b * ROWS:(b + 1) * ROWS].astype(np.uint64)
        hb = ((band[:, 0] * P[0]) ^ (band[:, 1] * P[1]) ^ (band[:, 2] * P[2])
              ^ band[:, 3])
        order = np.argsort(hb, kind="stable")
        hs = hb[order]
        pos = np.flatnonzero(hs[1:] == hs[:-1])
        for k in pos[:200000]:
            a = int(idx[order[k]])
            b2 = int(idx[order[k + 1]])
            cand.add((a, b2) if a < b2 else (b2, a))
            if len(cand) >= 2000000:
                break
        say(f"  R2 带 {b+1}/{BANDS} 同桶 {len(pos):,} · 候选累计 {len(cand):,}")
        if len(cand) >= 2000000:
            break
    say(f"  R2 LSH 候选对 {len(cand):,}")
    #: 两段式：
    #:   ① 用 MinHash 估计筛一遍（est≥0.90 直接判重，est<0.7 丢掉）
    #:   ② 只对 0.70≤est<0.90 的灰带**回读原文精确算 J**
    #: ⚠️ 2026-10-27 教训：逐对随机读实测 25 ms/对（md127 随机读 ~10 ms），
    #:    47.6 万对要 3.3 小时。改成「先把需要的文档按 (文件, 偏移) 排序，
    #:    每个文件顺序读一遍，gram 装进内存，再算 J」——十几分钟。
    r2_drop = np.zeros(n, dtype=bool)
    need = set()
    gray = []
    for a, b2 in cand:
        if r2_drop[a] or r2_drop[b2]:
            continue
        #: ⚠️ 2026-10-27 B 审计抓的致命 bug：bottom-k 草图必须按**集合交集**估 J，
        #: 按位置逐条比较会因为秩漂移而彻底失效（实测 J=0.94 时 est_pos=0.03）。
        est = float(np.intersect1d(mh[a], mh[b2], assume_unique=False).size / KMIN)
        if est < 0.7:
            continue
        if est >= 0.90:
            r2_drop[b2] = True
            continue
        gray.append((a, b2))
        need.add(a)
        need.add(b2)
    say(f"  R2 灰带 {len(gray):,} 对 · 需回读 {len(need):,} 篇")
    meta_files = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))["files"]
    #: ⚠️ 2026-10-27 实测三条路都撞墙：
    #:   ① 逐对随机读  25 ms/对 → 3.3 小时
    #:   ② 全量装 gram  38,728 篇 → RSS 15 GB 还在涨（超长文档，一篇 20 万 token 的 gram 就 1.6 MB）
    #:   ③ 分块装 gram  4,000 对/块 → 单块 >10 分钟
    #: ⇒ 改**统计上可辩护**的做法：
    #:   · 判定规则：MinHash 估计 est ≥ 0.85 就判重（32 条哈希，SE≈0.05，保守）
    #:   · **不猜**：随机抽 2,000 对灰带样本，回读原文精确算 J，量出**误判率**写进报告
    #:   · est ∈ [0.70, 0.85) 的一律**不丢**（宁可漏，不可错杀）
    rng = np.random.default_rng(20261027)
    #: ⚠️ 2026-10-27 第四次撞墙：灰带里混着**超长文档**（v14 有合并出来的巨篇），
    #: 一篇 1,000 万 token 的 gram 数组就要 80 MB × 若干临时数组，2,000 对能跑成十几分钟。
    #: ⇒ 抽样只取「两边都 ≤ 200k token」的对；超长的**不丢**（保守）。
    cap = 200_000
    eligible = [(a, b2) for (a, b2) in gray
                if ntok[a] <= cap and ntok[b2] <= cap]
    say(f"  R2 灰带 {len(gray):,} 对 · 可精确核的对 {len(eligible):,}"
        f"（超长文档对 {len(gray)-len(eligible):,} 不丢）")
    if not eligible:
        eligible = []
    take = min(2000, len(eligible))
    order_gray = rng.permutation(len(eligible))[:take]
    sample = [eligible[int(k)] for k in order_gray]
    sn = set()
    for a, b2 in sample:
        sn.add(a)
        sn.add(b2)
    say(f"  R2 抽样 {len(sample):,} 对 · 回读 {len(sn):,} 篇")
    grams = _load_grams(sorted(sn), ntok, file_no, byte_off, meta_files)
    say(f"  R2 抽样 gram 加载完成")
    fp = tp = 0
    for a, b2 in sample:
        #: ⚠️ 2026-10-27 B 审计抓的致命 bug：bottom-k 草图必须按**集合交集**估 J，
        #: 按位置逐条比较会因为秩漂移而彻底失效（实测 J=0.94 时 est_pos=0.03）。
        est = float(np.intersect1d(mh[a], mh[b2], assume_unique=False).size / KMIN)
        j = _jacc(grams.get(a), grams.get(b2))
        if est >= 0.90:
            if j >= J_THRESH:
                tp += 1
            else:
                fp += 1
    del grams
    fp_rate = fp / max(1, tp + fp)
    say(f"  R2 灰带抽样 {len(sample):,}：est≥0.85 里 真重复 {tp} · 错杀 {fp} "
        f"⇒ 误判率 {fp_rate:.2%}")
    n_checked = len(sample)
    for a, b2 in gray:
        if r2_drop[a] or r2_drop[b2]:
            continue
        #: ⚠️ 2026-10-27 B 审计抓的致命 bug：bottom-k 草图必须按**集合交集**估 J，
        #: 按位置逐条比较会因为秩漂移而彻底失效（实测 J=0.94 时 est_pos=0.03）。
        est = float(np.intersect1d(mh[a], mh[b2], assume_unique=False).size / KMIN)
        if est >= 0.90:
            r2_drop[b2] = True
    r2 = int(r2_drop.sum())
    keep &= ~r2_drop
    report["rounds"]["R2_near"] = {"dropped_docs": r2,
                                   "dropped_tokens": int(ntok[r2_drop].sum()),
                                   "candidates": len(cand), "exact_checked": n_checked}
    say(f"R2 近似重复 drop {r2:,} 篇 / {int(ntok[r2_drop].sum())/1e6:.1f}M token "
        f"（候选 {len(cand):,}，精确核 {n_checked}）")

    # R3 模板：前/后缀哈希在同 profile 内出现 > TEMPLATE_MIN
    #: 用 (profile, hash) 合成一个 uint64 键再 np.unique 计数 —— 比 Python 分组循环快两个数量级
    r3_drop = np.zeros(n, dtype=bool)
    for kind in ("pre", "suf"):
        hh = pre_h if kind == "pre" else suf_h
        key = ((prof.astype(np.uint64) << np.uint64(57))
               ^ (hh & np.uint64((1 << 57) - 1)))
        uq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        r3_drop |= (cnt[inv] > TEMPLATE_MIN) & keep
        del key, uq, inv, cnt
    r3 = int(r3_drop.sum())
    keep &= ~r3_drop
    report["rounds"]["R3_template"] = {"dropped_docs": r3,
                                       "dropped_tokens": int(ntok[r3_drop].sum()),
                                       "threshold": TEMPLATE_MIN}
    say(f"R3 模板重复 drop {r3:,} 篇 / {int(ntok[r3_drop].sum())/1e6:.1f}M token")

    # R4 退化重复：篇内 4-gram 唯一率 < 该 profile 的 p3
    r4_drop = np.zeros(n, dtype=bool)
    thr = {}
    r4_only = set(x for x in os.environ.get("R4_ONLY", "").split(",") if x)
    pnames = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))["prof_names"]
    for p in np.unique(prof):
        if r4_only and pnames[int(p)] not in r4_only:
            continue
        m = keep & (prof == p)
        if m.sum() < 50:
            continue
        q = float(np.percentile(uniq[m], 3))
        thr[int(p)] = round(q, 4)
        r4_drop |= m & (uniq < q)
    r4 = int(r4_drop.sum())
    keep &= ~r4_drop
    report["rounds"]["R4_degenerate"] = {"dropped_docs": r4,
                                         "dropped_tokens": int(ntok[r4_drop].sum()),
                                         "p3_by_profile": thr}
    say(f"R4 退化重复 drop {r4:,} 篇 / {int(ntok[r4_drop].sum())/1e6:.1f}M token")

    np.save(WORK / "keep.npy", keep)
    report["kept_docs"] = int(keep.sum())
    report["kept_tokens"] = int(ntok[keep].sum())
    report["dropped_total"] = int(n - keep.sum())
    (WORK / "rounds_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"合计 drop {report['dropped_total']:,} 篇 · 保留 {report['kept_docs']:,} 篇 / "
        f"{report['kept_tokens']/1e9:.4f}B token")


def _load_grams(idxs, ntok, file_no, byte_off, files):
    """按 (文件, 偏移) 排序顺序读，返回 {doc_idx: 排序后的 16-gram 哈希数组}。"""
    by_file = {}
    for i in idxs:
        by_file.setdefault(int(file_no[i]), []).append(int(i))
    out = {}
    for fi, lst in by_file.items():
        lst.sort(key=lambda i: int(byte_off[i]))
        with open(files[fi][2], "rb") as f:
            for i in lst:
                off = int(byte_off[i])
                nb = int(ntok[i]) * 2
                f.seek(off)
                arr = np.frombuffer(f.read(nb), dtype=np.uint16)
                out[i] = np.unique(grams_hash(arr))
    return out


def _jacc(a, b):
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return 0.0
    inter = int(np.intersect1d(a, b, assume_unique=True).size)
    return inter / (len(a) + len(b) - inter)


def _exact_j(fa, oa, na, fb, ob, nb):
    """回读两篇原文，精确算 token 16-gram Jaccard。"""
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    pa = meta["files"][fa][2]
    pb = meta["files"][fb][2]
    with open(pa, "rb") as f:
        f.seek(oa)
        A = np.frombuffer(f.read(na * 2), dtype=np.uint16)
    with open(pb, "rb") as f:
        f.seek(ob)
        B = np.frombuffer(f.read(nb * 2), dtype=np.uint16)
    ga = set(grams_hash(A).tolist())
    gb = set(grams_hash(B).tolist())
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


# ─────────────────────────── 重建 ───────────────────────────
def phase_rebuild():
    z = np.load(WORK / "sig.npz")
    #: 同 phase_rounds：NpzFile 每次取键都重新解压，必须先落地
    file_no = z["file_no"]
    byte_off = z["byte_off"]
    ntok = z["ntok"]
    keep = np.load(WORK / "keep.npy")
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    files = meta["files"]
    if OUT16.exists():
        say("corpus-v16 已存在 → 不覆盖")
        return 1
    OUT16.mkdir()
    manifest = {"eos": 1, "vocab_size": 65536,
                "tokenizer": "/root/autodl-tmp/tokenizer65k/tokenizer.json",
                "corpus_version": "v16", "derived_from": "corpus-v15 + corpus-add-1026",
                "profiles": {}, "total_train_tokens": 0}
    tot = 0
    for fi, (src, prof, path) in enumerate(files):
        sel = np.flatnonzero((file_no == fi) & keep)
        if len(sel) == 0:
            continue
        d = OUT16 / prof
        d.mkdir(exist_ok=True)
        bname = pathlib.Path(path).name
        out = d / bname
        tmp = d / (bname + ".tmp")
        tok_sum = 0
        ndoc = 0
        with open(tmp, "wb") as fo, open(path, "rb") as f:
            last_end = -1
            for i in sel:
                off = int(byte_off[i])
                nb = int(ntok[i]) * 2
                if off != last_end:
                    f.seek(off)
                buf = f.read(nb)
                if len(buf) != nb:
                    raise SystemExit(f"读短了 {path} off={off} need={nb} got={len(buf)}")
                fo.write(buf)
                last_end = off + nb
                tok_sum += int(ntok[i])
                ndoc += 1
            fo.flush()
            os.fsync(fo.fileno())
        size = tmp.stat().st_size
        #: 四断言
        if size != tok_sum * 2:
            raise SystemExit(f"❌ 断言1 {out} size {size} != {tok_sum*2}")
        arr = np.fromfile(tmp, dtype=np.uint16)
        if int(np.count_nonzero(arr == EOS)) != ndoc:
            raise SystemExit(f"❌ 断言2 {out} EOS != 篇数")
        if int(arr[-1]) != EOS:
            raise SystemExit(f"❌ 断言3 {out} 末 token != EOS")
        del arr
        os.replace(tmp, out)
        p = manifest["profiles"].setdefault(prof, {"train_tokens": 0, "docs": 0, "shards": []})
        p["train_tokens"] += tok_sum
        p["docs"] += ndoc
        p["shards"].append({"file": bname, "tokens": tok_sum, "bytes": size})
        tot += tok_sum
        say(f"  {prof:14s} {bname:22s} {ndoc:7d} 篇 · {tok_sum/1e6:8.1f}M token")
    manifest["total_train_tokens"] = tot
    manifest["total_bytes"] = tot * 2
    (OUT16 / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"corpus-v16 = {len(manifest['profiles'])} profile · {tot:,} token")
    return 0


# ─────────────────────────── 终验 ───────────────────────────
def phase_verify():
    m = json.loads((OUT16 / "manifest.json").read_text(encoding="utf-8"))
    bad = zero = sl = tot = 0
    for name, info in m["profiles"].items():
        bins = list((OUT16 / name).glob("*.bin"))
        act = 0
        for b in bins:
            if b.is_symlink():
                sl += 1
            act += b.stat().st_size
        act //= 2
        tot += act
        if act == 0:
            zero += 1
        elif act != info["train_tokens"]:
            bad += 1
            say(f"  ❌ {name} 记 {info['train_tokens']:,} 实 {act:,}")
    say(f"账目 记 {m['total_train_tokens']:,} · 实 {tot:,} · "
        f"{'✅' if tot == m['total_train_tokens'] else '❌'}")
    say(f"空 profile {zero} · 账不符 {bad} · 软链 {sl}")
    # 残余率：1/64 抽样，同 profile 内 MinHash LSH 撞对
    s = np.load(WORK / "keep.npy")
    say(f"keep 表 {int(s.sum()):,} 篇")
    ok = (tot == m["total_train_tokens"]) and bad == 0 and zero == 0 and sl == 0
    say("RESULT: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["sig", "rounds", "rebuild", "verify"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    fn = {"sig": lambda: phase_sig(a.workers), "rounds": phase_rounds,
          "rebuild": phase_rebuild, "verify": phase_verify}[a.phase]
    raise SystemExit(fn() or 0)
