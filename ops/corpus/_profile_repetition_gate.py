#!/usr/bin/env python
"""**profile 内部重复闸** —— 补上 16-gram 跨文档闸看不见的那一半。

## 为什么需要它

`_dupcheck_v3.py`（16-gram 内容定址）做的是**跨文档**去重：它抓「整篇重复」。
它**抓不住「每篇文档自己内部 90% 是模板」** —— 那种 profile 的 token 大部分是
同一段模板拼出来的，但**没有两篇文档完全相同**，所以跨文档闸报 0。
`tool2` 就是这种形态：模板化问答，每篇只换几个槽位。

## 每篇文档算三项（按 EOS=1 切分）

```
rep4         = 4-gram 最大重复次数 / 总 4-gram 数
               # 同一个 4-gram 出现 N 次，N 的最大值 / 总 4-gram
               # ⚠️ 它只对「短周期」有牙：周期 4 的模式给 1.0，
               #    但「重复一段 200 token ×200 次」只有 0.005（每个 4-gram 只出现 200 次，
               #    总数却有 4 万）—— 那种形态由 unique_ratio / zlib_ratio 抓。
unique_ratio = unique 4-gram 数 / 总 4-gram 数
zlib_ratio   = zlib.compress(doc_bytes, 6) 后长度 / 原始长度
               # 重复文本会压到 1/50 以下
```

判定：`rep4 > 0.5` / `unique_ratio < 0.25` / `zlib_ratio < 0.02` 任一命中 ⇒ 该篇 violation。

## 硬约束（0.5 核 + 2 GiB cgroup）

* 只 `open(..., "rb")` + `f.read(CH)`（CH = 8 MB）+ `np.frombuffer(..., uint16)`
* 每块 `posix_fadvise(DONTNEED)` 清页缓存
* **不** `np.asarray(..., int64)`（4 倍膨胀）、**不** `memmap`（页缓存算 RSS）、
  **不** `seen: set[int]`（1000 万 int = 700 MB）
* 抽样：每个 profile 最多 `--docs-per-profile` 篇（默认 20000），**随机偏移取**
* 单遍：zlib 在第一遍顺手算 ⇒ **不需要第二遍**（第二遍只在「要回读原文写新文件」
  时才必要，这里只统计不写文件）

## 用法

```bash
python -u _profile_repetition_gate.py --corp /root/autodl-tmp/corpus-v14 \\
    --out /root/autodl-tmp/_repgate.json \\
    [--fail-on-violation] [--docs-per-profile 20000]
```

退出码：`0` 全部通过 / `5` 有 profile 的 viol% > 20%（`--fail-on-violation` 时）。
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
import time
import zlib

import numpy as np

EOS = 1
CH = 8 << 20                    #: 8 MB / 块
REP4_MAX = 0.50                 #: 4-gram 最大重复次数 / 总 4-gram
UNIQ_MIN = 0.25                 #: unique 4-gram / 总 4-gram
ZLIB_MIN = 0.02                 #: zlib 压缩后 / 原始（≈ 50 倍）
VIOL_SHARE = 0.20               #: --fail-on-violation 的 viol% 阈值
DOCS_PER_PROFILE = 20000        #: 抽样篇数上限
MAX_DOC_TOKENS = 2_000_000      #: 单篇截断长度（防一篇占满内存）
MAX_READ_MB = 512               #: 每个 profile 的读盘预算（只读抽样窗口）

U16L = np.uint32(16)
C1 = np.uint32(0x85ebca6b)
C2 = np.uint32(0xc2b2ae35)


def fadv_dontneed(fd: int, off: int, length: int) -> None:
    """把刚读过的页缓存丢掉 —— 否则 RSS 峰值 ≈ 文件大小。"""
    try:
        os.posix_fadvise(fd, off, length, os.POSIX_FADV_DONTNEED)
    except (AttributeError, OSError):
        pass                    #: macOS / Windows 没有，静默退化


def h4(cat: np.ndarray, a_: np.ndarray, b_: np.ndarray) -> np.ndarray:
    """4-gram → uint32（murmur3 fmix32）。与 `_gate_corpus_v4.py` 同一实现。"""
    n = len(cat)
    m = n - 3
    a = a_[:m]
    b = b_[:m]
    np.copyto(a, cat[0:m])
    a <<= U16L
    np.copyto(b, cat[1:m + 1])
    a |= b
    np.copyto(b, cat[2:m + 2])
    b <<= U16L
    b += cat[3:m + 3]
    a ^= b
    a ^= a >> np.uint32(16)
    a *= C1
    a ^= a >> np.uint32(13)
    a *= C2
    a ^= a >> np.uint32(16)
    return a


def _buffers(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.empty(max(n, 1), np.uint32), np.empty(max(n, 1), np.uint32)


def doc_signals(tokens: np.ndarray, bufs: tuple[np.ndarray, np.ndarray] | None = None
                ) -> dict:
    """一篇文档（uint16 token 序列，**不含** EOS）的三项指标 + 是否 violation。

    返回 {"rep4", "unique_ratio", "zlib_ratio", "hits": [...]}；太短的文档返回 None。
    """
    L = int(tokens.size)
    if L < 8:
        return None
    if L > MAX_DOC_TOKENS:
        tokens = tokens[:MAX_DOC_TOKENS]
        L = MAX_DOC_TOKENS
    n4 = L - 3
    if bufs is None or bufs[0].size < n4:
        bufs = _buffers(n4)
    h = h4(tokens, bufs[0], bufs[1])
    #: np.unique 内部先 flatten（拷贝），所以直接吃 buf 的视图是安全的
    _vals, cnts = np.unique(h, return_counts=True)
    rep4 = float(cnts.max()) / n4
    uniq = float(_vals.size) / n4
    raw = tokens.tobytes()
    zr = len(zlib.compress(raw, 6)) / max(len(raw), 1)
    hits = []
    if rep4 > REP4_MAX:
        hits.append("rep4")
    if uniq < UNIQ_MIN:
        hits.append("unique")
    if zr < ZLIB_MIN:
        hits.append("zlib")
    return {"rep4": rep4, "unique_ratio": uniq, "zlib_ratio": zr, "hits": hits}


def profile_bins(root: pathlib.Path) -> dict[str, list[pathlib.Path]]:
    """corpus-vNN/<profile>/*.bin（一个 profile 可能有多个分片）。"""
    out: dict[str, list[pathlib.Path]] = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        bs = sorted(d.glob("*.bin"))
        if bs:
            out[d.name] = bs
    return out


def scan_profile(paths: list[pathlib.Path], target: int, max_read: int,
                 rng: random.Random, max_doc: int = MAX_DOC_TOKENS) -> dict:
    """抽 target 篇文档算指标。返回 {"docs", "meas": [...], "bytes_read"}。"""
    meas: list[tuple[float, float, float, list[str]]] = []
    bytes_read = 0
    #: 常驻两份 uint32 缓冲（2 × (MAX_DOC_TOKENS-3) × 4 B ≈ 16 MB），逐篇复用
    bufs = _buffers(max(max_doc - 3, 1))
    wasted = 0
    for p in paths:
        size = p.stat().st_size
        size -= size % 2
        if size < 8:
            continue
        if size <= CH:
            offsets = [0]
        else:
            n_win = max(1, min(max_read // CH, size // CH, 64))
            span = (size - CH) // n_win
            offsets = []
            for i in range(n_win):
                lo = i * span
                hi = min(size - CH, lo + span)
                o = rng.randrange(lo, hi) if hi > lo else lo
                offsets.append(o - (o % 2))
        #: ✅ 只用 open().read(CH) 分块；绝不用 memmap（页缓存算进 RSS）
        #: （本机 Python 3.14/Win 上 os.read(fd, 8MB) 会截断，所以不用 os.read）
        with open(p, "rb", buffering=0) as f:
            fd = f.fileno()
            for off in offsets:
                if len(meas) >= target:
                    break
                f.seek(off)
                raw = f.read(CH)
                fadv_dontneed(fd, off, len(raw))
                if len(raw) < 64:
                    continue
                bytes_read += len(raw)
                arr = np.frombuffer(raw, dtype=np.uint16)
                eos = np.flatnonzero(arr == EOS)
                if off > 0:
                    if eos.size == 0:            #: 整块在一篇巨文档内部 ⇒ 这块白读
                        wasted += 1
                        continue
                    prev = int(eos[0]) + 1
                else:
                    prev = 0
                for e in eos:
                    e = int(e)
                    if e < prev:
                        continue
                    seg = arr[prev:e]
                    prev = e + 1
                    if seg.size < 8:
                        continue
                    s = doc_signals(seg, bufs)
                    if s is not None:
                        meas.append((s["rep4"], s["unique_ratio"], s["zlib_ratio"],
                                     s["hits"]))
                    if len(meas) >= target:
                        break
        if len(meas) >= target:
            break
    return {"docs": len(meas), "meas": meas, "bytes_read": bytes_read, "wasted": wasted}


def summarize(name: str, res: dict, tokens: int, total_tokens: int) -> dict:
    m = res["meas"]
    docs = len(m)
    if not docs:
        return {"profile": name, "docs": 0, "viol_pct": 0.0, "rep4_med": 0.0,
                "rep4_p95": 0.0, "uniq_med": 0.0, "zlib_med": 0.0,
                "token_share_pct": 100.0 * tokens / max(total_tokens, 1),
                "tokens": tokens, "hits": {"rep4": 0, "unique": 0, "zlib": 0}}
    rep4 = np.fromiter((x[0] for x in m), dtype=np.float64, count=docs)
    uniq = np.fromiter((x[1] for x in m), dtype=np.float64, count=docs)
    zr = np.fromiter((x[2] for x in m), dtype=np.float64, count=docs)
    hits = {"rep4": 0, "unique": 0, "zlib": 0}
    viol = 0
    for x in m:
        if x[3]:
            viol += 1
            for k in x[3]:
                hits[k] += 1
    return {
        "profile": name, "docs": docs, "viol_pct": 100.0 * viol / docs,
        "rep4_med": float(np.median(rep4)), "rep4_p95": float(np.percentile(rep4, 95)),
        "uniq_med": float(np.median(uniq)), "zlib_med": float(np.median(zr)),
        "token_share_pct": 100.0 * tokens / max(total_tokens, 1),
        "tokens": tokens, "viol_docs": viol, "hits": hits,
        "bytes_read": res["bytes_read"], "wasted_windows": res["wasted"],
    }


HDR = ("profile                  docs     viol%   rep4_med  rep4_p95  uniq_med"
       "  zlib_med  token_share%")
ROW = ("{name:<22s}{docs:>8d}{viol:>9.1f}%{r4m:>11.3f}{r4p:>10.3f}{um:>10.3f}"
       "{zm:>10.3f}{sh:>12.2f}%")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corp", default="/root/autodl-tmp/corpus-v14",
                    help="<profile>/*.bin 目录结构")
    ap.add_argument("--out", default="/root/autodl-tmp/_repgate.json")
    ap.add_argument("--docs-per-profile", type=int, default=DOCS_PER_PROFILE)
    ap.add_argument("--max-read-mb", type=int, default=MAX_READ_MB,
                    help="每个 profile 的读盘预算")
    ap.add_argument("--max-doc-tokens", type=int, default=MAX_DOC_TOKENS)
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="超过就停（剩下的标 skipped，便于 2 小时上限）")
    ap.add_argument("--limit-profiles", type=int, default=0, help="只跑前 N 个")
    ap.add_argument("--only", default="", help="逗号分隔的 profile 白名单")
    ap.add_argument("--seed", type=int, default=20261025)
    ap.add_argument("--fail-on-violation", action="store_true",
                    help="任一 profile viol%% > 20%% 就 exit 5")
    a = ap.parse_args()

    root = pathlib.Path(a.corp)
    if not root.is_dir():
        print(f"✗ 目录不存在：{root}", flush=True)
        return 6
    bins = profile_bins(root)
    if a.only:
        want = {s.strip() for s in a.only.split(",") if s.strip()}
        bins = {k: v for k, v in bins.items() if k in want}
    if a.limit_profiles:
        bins = dict(list(bins.items())[: a.limit_profiles])
    if not bins:
        print(f"✗ {root} 下没有 <profile>/*.bin", flush=True)
        return 6

    tokens = {k: sum(p.stat().st_size for p in v) // 2 for k, v in bins.items()}
    total_tokens = sum(tokens.values())
    print(f"语料 {root} · {len(bins)} profile · {total_tokens/1e9:.3f}B token",
          flush=True)
    print(f"抽样 {a.docs_per_profile} 篇/profile · 读盘预算 {a.max_read_mb} MB"
          f" · 阈值 rep4>{REP4_MAX} / uniq<{UNIQ_MIN} / zlib<{ZLIB_MIN}", flush=True)
    print(HDR, flush=True)
    print("-" * len(HDR), flush=True)

    rng = random.Random(a.seed)
    t0 = time.time()
    rows: list[dict] = []
    skipped: list[str] = []
    for i, (name, ps) in enumerate(bins.items(), 1):
        if a.max_seconds and time.time() - t0 > a.max_seconds:
            skipped = list(bins)[i - 1:]
            print(f"\n⚠️ 时间预算 {a.max_seconds:.0f}s 用尽，跳过 {len(skipped)} 个 profile",
                  flush=True)
            break
        res = scan_profile(ps, a.docs_per_profile, a.max_read_mb << 20, rng,
                           a.max_doc_tokens)
        row = summarize(name, res, tokens[name], total_tokens)
        rows.append(row)
        print(ROW.format(name=name[:22], docs=row["docs"], viol=row["viol_pct"],
                         r4m=row["rep4_med"], r4p=row["rep4_p95"],
                         um=row["uniq_med"], zm=row["zlib_med"],
                         sh=row["token_share_pct"]), flush=True)

    rows.sort(key=lambda r: -r["viol_pct"])
    print("-" * len(HDR), flush=True)
    bad = [r for r in rows if r["viol_pct"] > 100 * VIOL_SHARE]
    print(f"\n扫描 {len(rows)} 个 profile · {time.time()-t0:.0f}s"
          f" · 分析 {sum(r['docs'] for r in rows):,} 篇", flush=True)
    if bad:
        print(f"\n🚨 {len(bad)} 个 profile 的 viol% > {100*VIOL_SHARE:.0f}%：", flush=True)
        for r in bad:
            print(f"   {r['profile']:22s} viol {r['viol_pct']:5.1f}% "
                  f"· rep4_med {r['rep4_med']:.3f} · uniq_med {r['uniq_med']:.3f}"
                  f" · zlib_med {r['zlib_med']:.3f}"
                  f" · 命中 rep4/uniq/zlib = "
                  f"{r['hits']['rep4']}/{r['hits']['unique']}/{r['hits']['zlib']}"
                  f" · 占 {r['token_share_pct']:.3f}% token", flush=True)
    else:
        print(f"✅ 没有 profile 的 viol% 超过 {100*VIOL_SHARE:.0f}%", flush=True)

    payload = {
        "corpus": str(root), "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "params": {"docs_per_profile": a.docs_per_profile,
                   "max_read_mb": a.max_read_mb,
                   "max_doc_tokens": a.max_doc_tokens, "seed": a.seed,
                   "chunk_mb": CH >> 20},
        "thresholds": {"rep4": REP4_MAX, "unique_ratio": UNIQ_MIN,
                       "zlib_ratio": ZLIB_MIN, "viol_share": VIOL_SHARE},
        "total_tokens": total_tokens,
        "profiles": {r["profile"]: r for r in rows},
        "violations_over_20pct": [r["profile"] for r in bad],
        "skipped": skipped,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n→ {out}", flush=True)

    if a.fail_on_violation and bad:
        print("❌ --fail-on-violation：有 profile 的模板占比超过阈值，拒绝构建",
              flush=True)
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
