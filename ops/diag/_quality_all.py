# -*- coding: utf-8 -*-
"""全桶文本质量扫描（2026-11-12）

对 quota 里的每个桶，按其 profile 目录抽样解码，统计：
  · CJK / ASCII 占比
  · 病句（的的/了了…）· 导航/盗版垃圾 · 长 ASCII 串
  · 重复标点 · 段落级重复率
产物：/root/_quality_report.md（markdown 表格，可直接贴进文档）

用法：python ops/diag/_quality_all.py [--sample 8000000] [--buckets a,b,c]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, "/root/repo")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
NEW = "/root/autodl-tmp/corpus-v21"
OLD = "/root/autodl-tmp/corpus-v20"
QUOTA = "/root/v21/v21_quota_ACTIVE.json"

CJK = re.compile(r"[\u4e00-\u9fff]")
BAD_PAIR = re.compile(r"(的的|了了|是是|在在|和和|我我|有有|不不|就就|都都)")
NAV = re.compile(r"(破解|电子书|免费下载|关注公众号|扫码|版权归|免责声明|点击查看|"
                 r"本书由|更多精彩|请记住本站|www\.|http|Copyright|All rights reserved)", re.I)
LONG_ASCII = re.compile(r"[A-Za-z0-9_\-./:]{24,}")
REP_PUNCT = re.compile(r"([，。！？；：、])\1{2,}")


def profiles_of(bucket):
    try:
        from ops.train._train_1b_v2 import BUCKETS
        return BUCKETS.get(bucket, [bucket])
    except Exception:
        return [bucket]


def shards_of(bucket, limit=2):
    for root in (NEW, OLD):
        for pr in profiles_of(bucket):
            d = os.path.join(root, pr)
            if not os.path.isdir(d):
                continue
            fs = [os.path.join(d, f) for f in sorted(os.listdir(d))
                  if f.endswith(".bin") and os.path.getsize(os.path.join(d, f)) > 0]
            if fs:
                return fs[:limit], f"{os.path.basename(root)}/{pr}"
    return [], "—"


def scan(tok, bucket, sample):
    fs, src = shards_of(bucket)
    if not fs:
        return None
    got, parts = 0, []
    for sp in fs:
        a = np.asarray(np.memmap(sp, dtype=np.uint16, mode="r"))
        take = min(a.size, sample - got)
        if take <= 0:
            break
        parts.append(tok.decode([int(t) for t in a[:take]]))
        got += take
        if got >= sample:
            break
    txt = "".join(parts)
    n = max(1, len(txt))
    chars = len(txt)
    cjk = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
    cjk_pct = 100 * cjk / n
    ascii_ = sum(1 for c in txt if ord(c) < 128)
    paras = [p for p in re.split(r"\n{1,}", txt) if len(p) > 30]
    seen, dup = set(), 0
    for p in paras:
        cjk_chars = "".join(CJK.findall(p))
        #: 非中文（code/math/en）用前 60 个字符做指纹，否则空串会让所有段落都「重复」
        key = hashlib.sha1((cjk_chars[:40] if len(cjk_chars) >= 20 else p[:60]).encode()).hexdigest()
        if key in seen:
            dup += 1
        else:
            seen.add(key)
    return {
        "bucket": bucket, "src": src, "tokens": got, "chars": chars,
        "cjk_pct": 100 * cjk / n, "ascii_pct": 100 * ascii_ / n,
        "bad_per_wan": 1e4 * len(BAD_PAIR.findall(txt)) / max(1, cjk if cjk_pct > 30 else chars),
        "nav_per_wan": 1e4 * len(NAV.findall(txt)) / max(1, cjk if cjk_pct > 30 else chars),
        "longascii_per_wan": 1e4 * len(LONG_ASCII.findall(txt)) / max(1, cjk if cjk_pct > 30 else chars),
        "rep_punct": len(REP_PUNCT.findall(txt)),
        "para_dup_pct": 100 * dup / max(1, len(paras)),
        "paras": len(paras),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=8_000_000)
    ap.add_argument("--buckets", default="")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    q = json.load(open(QUOTA, encoding="utf-8"))["by_bucket"]
    names = a.buckets.split(",") if a.buckets else sorted(q, key=lambda k: -q[k])
    rows = []
    for b in names:
        r = scan(tok, b, a.sample)
        if r is None:
            print(f"跳过 {b}（找不到分片）", flush=True)
            continue
        r["quota"] = q.get(b, 0) / 1e9
        rows.append(r)
        print(f"  {b:<16} CJK {r['cjk_pct']:5.1f}% · 病句 {r['bad_per_wan']:5.2f}/万 · "
              f"导航 {r['nav_per_wan']:5.2f}/万 · 长ASCII {r['longascii_per_wan']:6.2f}/万 · "
              f"重复标点 {r['rep_punct']:>6} · 段落重复 {r['para_dup_pct']:5.1f}%", flush=True)

    rows.sort(key=lambda r: -r["quota"])
    lines = ["| 桶 | 配额B | 抽样token | CJK% | ASCII% | 病句/万 | 导航/万 | 长ASCII/万 | 重复标点 | 段落重复% | 来源 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| `{r['bucket']}` | {r['quota']:.2f} | {r['tokens']:,} | {r['cjk_pct']:.1f} | "
                     f"{r['ascii_pct']:.1f} | {r['bad_per_wan']:.2f} | {r['nav_per_wan']:.2f} | "
                     f"{r['longascii_per_wan']:.2f} | {r['rep_punct']:,} | {r['para_dup_pct']:.1f} | "
                     f"{r['src']} |")
    md = "\n".join(lines)
    open("/root/_quality_report.md", "w", encoding="utf-8").write(md + "\n")
    print("\n" + md)
    print("\n写入 /root/_quality_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
