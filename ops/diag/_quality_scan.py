# -*- coding: utf-8 -*-
"""桶级文本质量扫描（抽样解码后统计，不占训练）。

关注 zh_web / ultrafine_zh 为什么 loss 长期 ~4：是「天然熵高」还是「数据脏」。
指标：
  · 机翻腔 / 病句：``的的`` ``了了`` ``you'll`` 这类混排
  · 导航/版权垃圾：``破解`` ``电子书`` ``下载`` 等站点尾注
  · 重复：段落级 sha1 去重率（前 40 个 CJK 字符）
  · 噪声：ASCII 连续串（URL/代码残余）、连续标点
"""
from __future__ import annotations

import collections
import hashlib
import os
import re
import sys

import numpy as np

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
NEW = "/root/autodl-tmp/corpus-v21"
OLD = "/root/autodl-tmp/corpus-v20"
PROFILES = {"zh_web": ["skypile_worker", "zh_extra"]}
TARGETS = ["zh_web", "ultrafine_zh", "books_zh", "wiki", "zh_pro", "en_other"]
SAMPLE_TOK = 20_000_000

CJK = re.compile(r"[\u4e00-\u9fff]")
BAD_PAIR = re.compile(r"(的的|了了|是是|在在|和和|我我|有有)")
NAV = re.compile(r"(破解|电子书|免费下载|关注公众号|扫码|版权归|Copyright|免责声明|点击查看)")
LONG_ASCII = re.compile(r"[A-Za-z0-9_\-./:]{24,}")
REP_PUNCT = re.compile(r"([，。！？；：])\1{2,}")


def shards_for(bucket):
    for root in (NEW, OLD):
        for name in PROFILES.get(bucket, [bucket]):
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                continue
            fs = [os.path.join(d, f) for f in sorted(os.listdir(d))
                  if f.endswith(".bin") and os.path.getsize(os.path.join(d, f)) > 0]
            if fs:
                return fs
    return []


def scan(tok, bucket):
    fs = shards_for(bucket)
    if not fs:
        print(f"  ⚠️ {bucket}: 找不到分片")
        return None
    got = 0
    text_parts = []
    for sp in fs:
        a = np.asarray(np.memmap(sp, dtype=np.uint16, mode="r"))
        take = min(a.size, SAMPLE_TOK - got)
        if take <= 0:
            break
        seg = a[:take]
        text_parts.append(tok.decode([int(t) for t in seg]))
        got += take
        if got >= SAMPLE_TOK:
            break
    txt = "".join(text_parts)
    n = max(1, len(txt))
    chars = list(txt)
    cjk = sum(1 for c in chars if "\u4e00" <= c <= "\u9fff")
    ascii_ = sum(1 for c in chars if ord(c) < 128)
    #: 段落级重复（按前 40 个 CJK 字符哈希）
    paras = [p for p in re.split(r"\n{1,}", txt) if len(p) > 30]
    seen, dup = set(), 0
    for p in paras:
        key = hashlib.sha1("".join(CJK.findall(p))[:40].encode()).hexdigest()
        if key in seen:
            dup += 1
        else:
            seen.add(key)
    res = {
        "tokens": got,
        "cjk": cjk,
        "chars": len(txt),
        "cjk_pct": 100 * cjk / n,
        "ascii_pct": 100 * ascii_ / n,
        "bad_pair": len(BAD_PAIR.findall(txt)),
        "nav": len(NAV.findall(txt)),
        "long_ascii": len(LONG_ASCII.findall(txt)),
        "rep_punct": len(REP_PUNCT.findall(txt)),
        "paras": len(paras),
        "para_dup_pct": 100 * dup / max(1, len(paras)),
        "per_10k_badpair": 1e4 * len(BAD_PAIR.findall(txt)) / max(1, cjk),
        "per_10k_nav": 1e4 * len(NAV.findall(txt)) / max(1, cjk),
    }
    return res


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    print(f"{'桶':<14}{'抽样token':>12}{'CJK%':>7}{'ASCII%':>7}"
          f"{'病句/万字':>10}{'导航/万字':>10}{'长ASCII/万':>11}"
          f"{'重复标点':>9}{'段落重复%':>10}")
    for b in TARGETS:
        r = scan(tok, b)
        if not r:
            continue
        print(f"{b:<14}{r['tokens']:>12,}{r['cjk_pct']:>7.1f}{r['ascii_pct']:>7.1f}"
              f"{r['per_10k_badpair']:>10.2f}{r['per_10k_nav']:>10.2f}"
              f"{1e4*r['long_ascii']/max(1,r['cjk']):>11.2f}"
              f"{r['rep_punct']:>9}{r['para_dup_pct']:>10.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
