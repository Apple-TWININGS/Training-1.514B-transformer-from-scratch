# -*- coding: utf-8 -*-
"""段级去重（含分层两遍）2026-11-12

模式：
  --inspect   看重复长什么样（哪些段落重复、重复几次、样例）
  --dry-run   模拟去重，只报告缩减率（可用 --keep N 或 --sample-tokens 快速估）
  --apply     按 keep=N 写新分片到 corpus-v22/<bucket>/<name>_clean.bin
  --tiered    两遍分层去重（推荐）：先全量统计，再按出现次数决定保留几份
                出现 > hi 次  → 只留 1 份（病态重复，如逐页重复的页眉）
                2..hi 次      → 留 2 份（合法重复：法规合并版、年报修订版）
                只出现 1 次   → 全留

指纹口径：
  段内空白归一后，取前 40 个 CJK 字符的 sha1；CJK 不足 20 字时回退到前 60 个字符。
  CJK < 20 且长度 < 60 的段落**不参与去重**（避免误删表格行、公式碎片）。
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import os
import re
import sys

import numpy as np

sys.path.insert(0, "/root/repo")

CJK = re.compile(r"[\u4e00-\u9fff]")
WS = re.compile(r"\s+")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
ROOTS = ("/root/autodl-tmp/corpus-v21", "/root/autodl-tmp/corpus-v20")
OUTROOT = "/root/autodl-tmp/corpus-v22"


def fingerprint(para: str):
    norm = WS.sub("", para)
    cjk = "".join(CJK.findall(norm))
    if len(cjk) >= 20:
        return hashlib.sha1(cjk[:40].encode()).hexdigest()
    if len(norm) >= 60 and len(cjk) < 8:
        return hashlib.sha1(norm[:60].encode()).hexdigest()
    return None


def buckets_for(name: str):
    """按 BUCKETS 映射找到该桶所有 profile 的分片。"""
    try:
        from ops.train._train_1b_v2 import BUCKETS
        profs = BUCKETS.get(name, [name])
    except Exception:
        profs = [name]
    for root in ROOTS:
        out = []
        for pr in profs:
            d = os.path.join(root, pr)
            if not os.path.isdir(d):
                continue
            fs = [os.path.join(d, f) for f in sorted(os.listdir(d))
                  if f.endswith(".bin") and os.path.getsize(os.path.join(d, f)) > 0]
            if fs:
                out.append((pr, fs))
        if out:
            return out
    return []


def iter_shards(profl, max_bins=0):
    for pr, fs in profl:
        for sp in (fs[:max_bins] if max_bins else fs):
            yield pr, sp


def inspect(tok, bucket, n_show=5):
    profl = buckets_for(bucket)
    if not profl:
        print(f"  ⚠️ {bucket}: 找不到分片")
        return
    print(f"\n== {bucket} 重复诊断 ==")
    cnt = collections.Counter()
    samples = {}
    total = 0
    for pr, sp in iter_shards(profl, max_bins=6):
        arr = np.asarray(np.memmap(sp, dtype=np.uint16, mode="r"))
        take = min(arr.size, 8_000_000)
        total += take
        txt = tok.decode([int(t) for t in arr[:take]])
        for para in re.split(r"\n{1,}", txt):
            key = fingerprint(para)
            if not key:
                continue
            cnt[key] += 1
            samples.setdefault(key, para.strip()[:120])
    if not cnt:
        print("  没有可去重的段落")
        return
    tot = sum(cnt.values())
    red = sum(v - 1 for v in cnt.values())
    print(f"  抽样 token {total:,} · 段落 {tot:,} · 冗余段 {red:,}（{100*red/tot:.1f}%）")
    for key, v in cnt.most_common(n_show):
        print(f"    ×{v:<6} {samples[key]!r}")
    print(f"  只出现 1 次: {sum(1 for v in cnt.values() if v == 1):,}")


def dedupe(tok, bucket, apply=False, max_bins=0, a_sample=0, keep=1):
    profl = buckets_for(bucket)
    if not profl:
        print(f"  ⚠️ {bucket}: 找不到分片")
        return
    seen = collections.Counter()
    tin = tout = dropped = 0
    dst = os.path.join(OUTROOT, bucket)
    if apply:
        os.makedirs(dst, exist_ok=True)
    for pr, sp in iter_shards(profl, max_bins):
        arr = np.asarray(np.memmap(sp, dtype=np.uint16, mode="r"))
        if a_sample:
            if tin >= a_sample:
                continue
            arr = arr[: max(0, a_sample - tin)]
        ids = arr.astype(np.int64, copy=False).tolist()
        tin += len(ids)
        out = []
        for para in re.split(r"\n{1,}", tok.decode(ids)):
            key = fingerprint(para)
            if key is None:
                out.append(para)
                continue
            if seen[key] >= keep:
                dropped += 1
                continue
            seen[key] += 1
            out.append(para)
        out_ids = tok.encode("\n".join(out)).ids
        tout += len(out_ids)
        if apply:
            name = os.path.basename(sp).replace(".bin", "_clean.bin")
            np.asarray(out_ids, dtype=np.uint16).tofile(os.path.join(dst, name))
        print(f"    {os.path.basename(sp)}  {len(ids):>11,} → {len(out_ids):>11,} "
              f"({100*(1-len(out_ids)/max(1,len(ids))):.1f}%)", flush=True)
    print(f"  [{bucket}] {tin:,} → {tout:,} token（缩减 {100*(1-tout/max(1,tin)):.2f}%）"
          f" · 删段 {dropped:,}")


def tiered(tok, bucket, apply=False, max_bins=0, hi=20, keep_hi=1, keep_lo=2):
    """两遍分层：先统计，再过滤。"""
    profl = buckets_for(bucket)
    if not profl:
        print(f"  ⚠️ {bucket}: 找不到分片")
        return
    print(f"  [{bucket}] 第 1 遍：统计出现次数…", flush=True)
    cnt = collections.Counter()
    tin = 0
    for pr, sp in iter_shards(profl, max_bins):
        arr = np.asarray(np.memmap(sp, dtype=np.uint16, mode="r"))
        tin += int(arr.size)
        for para in re.split(r"\n{1,}", tok.decode([int(t) for t in arr])):
            key = fingerprint(para)
            if key:
                cnt[key] += 1
    hist = collections.Counter()
    for v in cnt.values():
        hist[min(v, hi + 1)] += 1
    print(f"    指纹 {len(cnt):,} · 出现1次 {hist[1]:,} · 2-{hi}次 "
          f"{sum(hist[k] for k in range(2, hi + 1)):,} · >{hi}次 {hist[hi + 1]:,}", flush=True)

    print(f"  [{bucket}] 第 2 遍：写新分片…", flush=True)
    seen = collections.Counter()
    tout = dropped = 0
    dst = os.path.join(OUTROOT, bucket)
    if apply:
        os.makedirs(dst, exist_ok=True)
    for pr, sp in iter_shards(profl, max_bins):
        arr = np.asarray(np.memmap(sp, dtype=np.uint16, mode="r"))
        out = []
        for para in re.split(r"\n{1,}", tok.decode([int(t) for t in arr])):
            key = fingerprint(para)
            if key is None:
                out.append(para)
                continue
            allow = keep_hi if cnt[key] > hi else keep_lo
            if seen[key] >= allow:
                dropped += 1
                continue
            seen[key] += 1
            out.append(para)
        out_ids = tok.encode("\n".join(out)).ids
        tout += len(out_ids)
        if apply:
            name = os.path.basename(sp).replace(".bin", "_clean.bin")
            np.asarray(out_ids, dtype=np.uint16).tofile(os.path.join(dst, name))
        print(f"    {os.path.basename(sp)}  {arr.size:>11,} → {len(out_ids):>11,} "
              f"({100*(1-len(out_ids)/max(1,arr.size)):.1f}%)", flush=True)
    print(f"  [{bucket}] {tin:,} → {tout:,} token（缩减 {100*(1-tout/max(1,tin)):.2f}%）"
          f" · 删段 {dropped:,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", required=True)
    ap.add_argument("--mode", choices=["inspect", "dry-run", "apply", "tiered"],
                    default="inspect")
    ap.add_argument("--max-bins", type=int, default=0)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--sample-tokens", type=int, default=0)
    ap.add_argument("--hi", type=int, default=20)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    for b in [x.strip() for x in a.buckets.split(",") if x.strip()]:
        if a.mode == "inspect":
            inspect(tok, b)
        elif a.mode == "tiered":
            print(f"\n== {b}（分层两遍，hi={a.hi}）==")
            tiered(tok, b, apply=True, max_bins=a.max_bins, hi=a.hi)
        else:
            print(f"\n== {b}（{a.mode}，keep={a.keep}）==")
            dedupe(tok, b, apply=(a.mode == "apply"), max_bins=a.max_bins,
                   a_sample=a.sample_tokens, keep=a.keep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
