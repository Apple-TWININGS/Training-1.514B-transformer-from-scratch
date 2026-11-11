# -*- coding: utf-8 -*-
"""看重复 + 安全去重（2026-11-12）

先诊断后动手：
  --inspect  看重复长什么样（哪些段落重复、重复几次、样例）
  --dry-run  模拟去重，只报告「会删多少 / 保留多少 / 删的样例」
  --apply    真正写新分片到 corpus-v22/<bucket>/<name>_clean.bin

去重口径（段级）：
  指纹 = 前 40 个 CJK 字符的 sha1；非中文段落回退到前 60 个字符
  只对「CJK ≥ 20 字」的段落做去重（避免误删公式行、表格行）
  段内空白归一后再取指纹（防「同一段不同缩进」漏判）
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re

import sys

import numpy as np

sys.path.insert(0, "/root/repo")

CJK = re.compile(r"[\u4e00-\u9fff]")
WS = re.compile(r"\s+")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"


def fingerprint(para: str) -> str | None:
    """返回指纹；不值得去重的段落返回 None。"""
    norm = WS.sub("", para)
    cjk = "".join(CJK.findall(norm))
    if len(cjk) >= 20:
        return hashlib.sha1(cjk[:40].encode()).hexdigest()
    if len(norm) >= 60 and len(cjk) < 8:
        return hashlib.sha1(norm[:60].encode()).hexdigest()
    return None


def shards(bucket):
    for root in ("/root/autodl-tmp/corpus-v21", "/root/autodl-tmp/corpus-v20"):
        d = os.path.join(root, bucket)
        if os.path.isdir(d):
            fs = [os.path.join(d, f) for f in sorted(os.listdir(d))
                  if f.endswith(".bin") and os.path.getsize(os.path.join(d, f)) > 0]
            if fs:
                return fs
    return []


def buckets_for(name: str):
    from ops.diag._quality_all import profiles_of
    for root in ("/root/autodl-tmp/corpus-v21", "/root/autodl-tmp/corpus-v20"):
        out = []
        for pr in profiles_of(name):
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


def inspect(tok, bucket, n_show=5):
    profl = buckets_for(bucket)
    if not profl:
        print(f"  ⚠️ {bucket}: 找不到分片")
        return
    print(f"\n== {bucket} 重复诊断 ==")
    cnt = collections.Counter()
    samples = {}
    total_tok = 0
    for pr, fs in profl:
        for sp in fs[:6]:
            arr = np.asarray(np.memmap(sp, dtype=np.uint16, mode="r"))
            txt = tok.decode([int(t) for t in arr[: 8_000_000]])
            total_tok += min(arr.size, 8_000_000)
            for para in re.split(r"\n{1,}", txt):
                key = fingerprint(para)
                if not key:
                    continue
                cnt[key] += 1
                if key not in samples:
                    samples[key] = para.strip()[:120]
    if not cnt:
        print("  没有可去重的段落")
        return
    tot = sum(cnt.values())
    dup_paras = sum(v - 1 for v in cnt.values())
    print(f"  抽样 token {total_tok:,} · 可统计段落 {tot:,} · "
          f"重复冗余段落 {dup_paras:,}（{100*dup_paras/tot:.1f}%）")
    print("  重复次数 top:")
    for key, v in cnt.most_common(n_show):
        print(f"    ×{v:<5} {samples[key]!r}")
    print(f"  只出现 1 次的段落: {sum(1 for v in cnt.values() if v == 1):,}")


def dedupe(tok, bucket, apply=False, max_bins=0, a_sample=0, keep=1):
    profl = buckets_for(bucket)
    if not profl:
        print(f"  ⚠️ {bucket}: 找不到分片")
        return
    seen = {}
    tin = tout = dropped = kept = 0
    hist = collections.Counter()
    removed_samples = []
    dst = os.path.join("/root/autodl-tmp/corpus-v22", bucket)
    if apply:
        os.makedirs(dst, exist_ok=True)
    for pr, fs in profl:
        for sp in (fs[:max_bins] if max_bins else fs):
            arr = np.asarray(np.memmap(sp, dtype=np.uint16, mode="r"))
            if a_sample and tin >= a_sample:
                break
            if a_sample:
                arr = arr[: max(0, a_sample - tin)]
            ids = arr.astype(np.int64, copy=False).tolist()
            tin += len(ids)
            txt = tok.decode(ids)
            out = []
            for para in re.split(r"\n{1,}", txt):
                key = fingerprint(para)
                if key is None:
                    out.append(para)
                    kept += 1
                    continue
                hit = seen.get(key, 0)
                if hit >= keep:
                    dropped += 1
                    if len(removed_samples) < 3:
                        removed_samples.append(para.strip()[:100])
                    continue
                seen[key] = hit + 1
                out.append(para)
                kept += 1
            new = "\n".join(out)
            out_ids = tok.encode(new).ids
            tout += len(out_ids)
            if apply:
                name = os.path.basename(sp).replace(".bin", "_clean.bin")
                np.asarray(out_ids, dtype=np.uint16).tofile(os.path.join(dst, name))
            print(f"    {os.path.basename(sp)}  {len(ids):>11,} → {len(out_ids):>11,} "
                  f"({100*(1-len(out_ids)/max(1,len(ids))):.1f}%)", flush=True)
    print(f"  [{bucket}] {tin:,} → {tout:,} token（缩减 {100*(1-tout/max(1,tin)):.2f}%）"
          f" · 保留段 {kept:,} · 删重复段 {dropped:,}")
    if removed_samples:
        print("  删掉的样例：")
        for s in removed_samples:
            print(f"    - {s!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buckets", required=True, help="逗号分隔")
    ap.add_argument("--mode", choices=["inspect", "dry-run", "apply"], default="inspect")
    ap.add_argument("--max-bins", type=int, default=0)
    ap.add_argument("--sample-tokens", type=int, default=0, help="每桶只抽这么多 token（估计用）")
    ap.add_argument("--keep", type=int, default=1, help="同一段允许保留几份（1=只留第一份）")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    for b in a.buckets.split(","):
        b = b.strip()
        if not b:
            continue
        if a.mode == "inspect":
            inspect(tok, b)
        else:
            print(f"\n== {b} ({a.mode}) ==")
            dedupe(tok, b, apply=(a.mode == "apply"), max_bins=a.max_bins,
                    a_sample=a.sample_tokens, keep=a.keep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
