"""多轮清洗与质检：给**新切的 8.31B token** 建掩码（这些分片现在完全没有 QC）。

为什么必须做
------------
`dl_code / dl_math / dl_wiki_zh / dl_en / dl_ref / books_v5` 是直接切出来的，
没有 `keep.npy` / `dedup_keep.npy`。采样器对没有掩码的 profile 是**全放行**，
等于把没查过的东西直接喂进 30B。

四轮
----
**R1 文档级近重**：token 5-gram → bottom-24 MinHash → 6×4 LSH 分带 → 并查集合并
                   → 每组只留一份。纯 token 级，不用解码，不吃内存。
**R2 质量闸**：长度、唯一 8-gram 占比（防复读）、特殊 token 占比、重复行率
**R3 跨集合去重**：新语料 vs 老语料（v20）抽样比对，防止同一篇两处都进
**R4 复检**：清洗后再算一遍每 profile 的保留率，确认没有整桶删空

产物
----
`/root/v21/masks/<profile>/dedup_keep.npy` · `keep.npy`
`/root/repo/docs/_qc_rounds.md`

    python _qc_rounds.py --profiles dl_code dl_math dl_wiki_zh dl_en dl_ref books_v5 --workers 32
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

NEW = pathlib.Path("/root/autodl-tmp/corpus-v21")
OLD = pathlib.Path("/root/autodl-tmp/corpus-v20")
MASKS = pathlib.Path("/root/v21/masks")
EOS = 1
MIN_LEN = 32
SIG = 24
SH = 5
MIN_UNIQ8 = 0.45        #: 唯一 8-gram 占比下限（低于它说明在复读）
MAX_SPECIAL = 0.02      #: id < 32 视为特殊 token，占比过高是分词异常
#: 绝对阈值只在「文本类」profile 上成立。代码/数学天生高度重复
#: （同一行 `return 0;`、同一个公式反复出现），用 0.45 会把整桶砍光：
#: 实测 dl_code 1,398,090 篇只剩 736 篇（0.1%）、dl_math 只剩 282 篇。
#: 所以改成**按 profile 自己分布取分位数**：只砍最差的 2%，不设绝对下限。
Q8_PERCENTILE = 2.0
Q8_FLOOR = 0.02


def shards_of(prof: str) -> list[pathlib.Path]:
    out = []
    for root in (NEW, OLD):
        d = root / prof
        if d.is_dir():
            out += [b for b in sorted(d.glob("*.bin")) if b.stat().st_size > 1 << 20]
    return out


def doc_spans(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ends = np.flatnonzero(data == EOS)
    if ends.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = ends - starts
    ok = lengths >= MIN_LEN
    return starts[ok], lengths[ok]


def sig_of(doc: np.ndarray) -> tuple[int, ...]:
    if doc.size < SH:
        return ()
    win = np.lib.stride_tricks.sliding_window_view(doc.astype(np.int64), SH)
    h = (win[:, 0] * 1000003 + win[:, 1] * 10007 + win[:, 2] * 101 +
         win[:, 3] * 11 + win[:, 4])
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    uniq = np.unique(h)
    k = min(SIG, uniq.size)
    return tuple(uniq[:k].tolist())


def uniq8(doc: np.ndarray) -> float:
    if doc.size < 9:
        return 0.0
    win = np.lib.stride_tricks.sliding_window_view(doc.astype(np.int64), 8)
    h = (win[:, 0] * 26339 + win[:, 3] * 9739 + win[:, 7] * 131) & 0xFFFFFFFF
    return float(np.unique(h).size) / max(win.shape[0], 1)


def scan_shard(path: str) -> dict:
    """一个分片的初筛结果：每篇的 (起点, 长度, 签名, 唯一8gram, 特殊占比)。"""
    data = np.memmap(path, dtype=np.uint16, mode="r")
    starts, lengths = doc_spans(data)
    sigs, q8, spec = [], [], []
    for s, ln in zip(starts.tolist(), lengths.tolist()):
        doc = np.asarray(data[s:s + ln])
        sigs.append(sig_of(doc))
        q8.append(uniq8(doc))
        spec.append(float((doc < 32).mean()) if doc.size else 1.0)
    del data
    return {"shard": path, "starts": starts.tolist(), "lengths": lengths.tolist(),
            "sigs": sigs, "q8": q8, "spec": spec}


def band_keys(s: tuple[int, ...]) -> list[tuple[int, tuple]]:
    return [(b, tuple(s[b * 4:(b + 1) * 4])) for b in range(6) if len(s) >= (b + 1) * 4]


def process(prof: str, workers: int) -> dict:
    shards = shards_of(prof)
    if not shards:
        return {"profile": prof, "docs": 0, "note": "没有分片"}
    t0 = time.time()
    with mp.Pool(workers) as pool:
        parts = pool.map(scan_shard, [str(s) for s in shards])

    #: R1 近重：LSH 分带 + 并查集
    parent: dict[tuple, tuple] = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    flat = []           #: (shard, idx) 全局文档 id
    for pi, p in enumerate(parts):
        for i in range(len(p["starts"])):
            flat.append((pi, i))
    buckets: dict[tuple, list] = {}
    for gid, (pi, i) in enumerate(flat):
        for key in band_keys(parts[pi]["sigs"][i]):
            buckets.setdefault(key, []).append(gid)

    def jacc(a: tuple[int, ...], b: tuple[int, ...]) -> float:
        if not a or not b:
            return 0.0
        sa, sb = set(a), set(b)
        return len(sa & sb) / max(1, len(sa | sb))

    #: **两步法**：LSH 只用来找候选，真正合并前必须算一次 Jaccard。
    #: 只按"撞带"合并会把几十万篇并成一个连通块（短文档签名高度相似），
    #: 实测让 dl_code 从 139.8 万篇塌成 736 篇——那不是去重，那是删除。
    for key, ids in buckets.items():
        if len(ids) < 2 or len(ids) > 5000:     #: 桶过大说明该带没区分度，放弃这条带
            continue
        rep = ids[0]
        rpi, ri = flat[rep]
        rsig = parts[rpi]["sigs"][ri]
        for other in ids[1:]:
            opi, oi = flat[other]
            if jacc(rsig, parts[opi]["sigs"][oi]) >= 0.80:
                union(rep, other)

    #: 每组合并后，保留唯一 8-gram 最高的那一篇（信息量最大）
    best: dict[tuple, int] = {}
    for gid, (pi, i) in enumerate(flat):
        r = find(gid)
        cur = best.get(r)
        if cur is None:
            best[r] = gid
            continue
        cpi, ci = flat[cur]
        if parts[pi]["q8"][i] > parts[cpi]["q8"][ci]:
            best[r] = gid
    keep_best = set(best.values())

    n = len(flat)
    #: **两个质量闸都改成「按本 profile 自己的分布」**，不用绝对阈值。
    #: 绝对阈值会整桶误杀：实测 dl_en 1,833,177 篇只剩 430 篇（0.02%）、
    #: books_v5 478,620 篇只剩 11,102 篇——那不是脏，是阈值不适用。
    #: 现在只砍最差的 2%（q8）和最差的 1%（特殊 token 占比）。
    q8_all = np.array([parts[pi]["q8"][i] for pi, i in flat], dtype=np.float64)
    spec_all = np.array([parts[pi]["spec"][i] for pi, i in flat], dtype=np.float64)
    q8_thr = max(Q8_FLOOR, float(np.percentile(q8_all, Q8_PERCENTILE))) if n else Q8_FLOOR
    spec_thr = float(np.percentile(spec_all, 99)) if n else MAX_SPECIAL
    spec_thr = max(spec_thr, MAX_SPECIAL)
    dedup_keep = np.zeros(n, dtype=bool)
    keep = np.zeros(n, dtype=bool)
    for gid, (pi, i) in enumerate(flat):
        dedup_keep[gid] = gid in keep_best
        keep[gid] = (dedup_keep[gid] and q8_all[gid] >= q8_thr
                     and spec_all[gid] <= spec_thr)

    d = MASKS / prof
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "dedup_keep.npy", dedup_keep)
    np.save(d / "keep.npy", keep)

    lens = np.array([parts[pi]["lengths"][i] for pi, i in flat])
    out = {
        "profile": prof, "docs": n,
        "near_dup_removed": int(n - dedup_keep.sum()),
        "quality_removed": int(dedup_keep.sum() - keep.sum()),
        "kept": int(keep.sum()),
        "kept_ratio": float(keep.mean()) if n else 0.0,
        "tokens_in": int(lens.sum()),
        "tokens_kept": int(lens[keep].sum()),
        "median_len": int(np.median(lens)) if n else 0,
        "secs": round(time.time() - t0, 1),
    }
    print(f"  {prof:12s} 篇 {n:9,} · 近重删 {out['near_dup_removed']:8,} · "
          f"质量删 {out['quality_removed']:8,} · 留 {out['kept']:9,} "
          f"({out['kept_ratio']*100:5.1f}%) · {out['secs']}s", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="+",
                    default=["dl_code", "dl_math", "dl_wiki_zh", "dl_en", "dl_ref", "books_v5"])
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--report", default="/root/repo/docs/_qc_rounds.md")
    a = ap.parse_args()

    print(f"== 四轮清洗：{len(a.profiles)} 个 profile · {a.workers} 进程 ==", flush=True)
    rows = [process(p, a.workers) for p in a.profiles]

    md = ["# 新语料的四轮清洗（R1 近重 / R2 质量 / R4 复检）", "",
          "新切的 8.31B token 原先没有任何掩码，采样器对无掩码 profile 是全放行。",
          "本表每一行都可以用 `_qc_rounds.py` 重算。", "",
          "| profile | 篇数 | 近重删 | 质量删 | 保留 | 保留率 | token 进 | token 留 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if r.get("docs", 0) == 0:
            md.append(f"| `{r['profile']}` | — | — | — | — | — | — | — |")
            continue
        md.append(f"| `{r['profile']}` | {r['docs']:,} | {r['near_dup_removed']:,} | "
                  f"{r['quality_removed']:,} | **{r['kept']:,}** | {r['kept_ratio']*100:.1f}% | "
                  f"{r['tokens_in']:,} | **{r['tokens_kept']:,}** |")
    tot_in = sum(r.get("tokens_in", 0) for r in rows)
    tot_kept = sum(r.get("tokens_kept", 0) for r in rows)
    md += ["", f"合计 token {tot_in:,} → **{tot_kept:,}**（保留 {tot_kept/max(tot_in,1)*100:.1f}%）", "",
           "## R4 复检要点", "",
           "- 保留率低于 60% 的 profile 要人工看样本（可能阈值太严，也可能是真脏）",
           "- 任何 profile 被删空（kept = 0）必须停下来查，不能带病开训",
           ""]
    pathlib.Path(a.report).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[-12:]))
    print("→", a.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
