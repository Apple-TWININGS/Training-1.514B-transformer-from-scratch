# -*- coding: utf-8 -*-
"""深度检查 zh_web / ultrafine_zh：loss 为什么长期在 4 左右。

四件事：
  1. 分桶/分 profile 的 loss 分布（近 200k 步）
  2. 抽样解码真实 batch，人工看文本质量
  3. token 层面统计：全零比例、稀有 token、ASCII/标点占比、重复片段
  4. 与 en_other / books_zh / wiki 对照（判断是"桶本身熵高"还是"数据脏"）
"""
from __future__ import annotations

import collections
import json
import os
import statistics
import sys

import numpy as np

LOG = "/root/autodl-tmp/ckpt_31b_v2/log.jsonl"
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
NEW = "/root/autodl-tmp/corpus-v21"
OLD = "/root/autodl-tmp/corpus-v20"
LOOKBACK = 200_000
FOCUS = ("zh_web", "ultrafine_zh")
PEERS = ("en_other", "books_zh", "wiki", "code")


def load_log():
    rows = []
    with open(LOG, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            if "step" in d and "loss" in d:
                rows.append(d)
    return rows


def loss_summary(rows):
    last = max(r["step"] for r in rows)
    rows = [r for r in rows if r["step"] >= last - LOOKBACK]
    by_b = collections.defaultdict(list)
    by_p = collections.defaultdict(list)
    for r in rows:
        by_b[r.get("bucket", "?")].append(r["loss"])
        by_p[(r.get("bucket", "?"), r.get("profile", "?"))].append(r["loss"])
    print(f"\n== 近 {LOOKBACK//1000}k 步（截至 step {last:,}）分桶 loss ==")
    print(f"{'桶':<16}{'样本':>6}{'中位':>8}{'均值':>8}{'最小':>8}{'最大':>8}")
    for b, v in sorted(by_b.items(), key=lambda kv: -statistics.median(kv[1])):
        print(f"{b:<16}{len(v):>6}{statistics.median(v):>8.3f}{statistics.mean(v):>8.3f}"
              f"{min(v):>8.3f}{max(v):>8.3f}")
    print("\n== 关注桶的 profile 细分 ==")
    for b in FOCUS:
        print(f"  [{b}]")
        for (bb, p), v in sorted(by_p.items()):
            if bb == b:
                print(f"    {p:<22}{len(v):>5} 条 · 中位 {statistics.median(v):.3f}")
    return last


#: 桶名不一定等于目录名（zh_web 由 skypile_worker / skypile_019 / zh_extra 组成）
PROFILES = {
    "zh_web": ["skypile_worker", "skypile_019", "zh_extra"],
    "en_other": ["skypile_en", "pile_en"],
}


def find_shards(bucket):
    names = PROFILES.get(bucket, [bucket])
    for root in (NEW, OLD):
        for name in names:
            d = os.path.join(root, name)
            if os.path.isdir(d):
                fs = [os.path.join(d, f) for f in sorted(os.listdir(d))
                      if f.endswith(".bin") and os.path.getsize(os.path.join(d, f)) > 0]
                if fs:
                    return fs, f"{root}/{name}"
    return [], None


def peek_tokens(tok, bucket, n_bins=2, span=4096):
    shards, root = find_shards(bucket)
    if not shards:
        print(f"  ⚠️ 找不到 {bucket} 的分片")
        return
    print(f"\n== {bucket} 抽样（{len(shards)} 个分片，来自 {root}）==")
    zeros = total = 0
    ascii_chars = cjk = punct = 0
    dup3 = collections.Counter()
    for sp in shards[:n_bins]:
        if os.path.getsize(sp) == 0:
            continue
        a = np.asarray(np.memmap(sp, dtype=np.uint16, mode='r'))
        z = int((a == 0).sum())
        zeros += z
        total += a.size
        for off in (0, max(0, a.size // 2)):
            seg = a[off:off + span]
            if not seg.size:
                continue
            txt = tok.decode([int(t) for t in seg])
            ch = list(txt)
            ascii_chars += sum(1 for c in ch if ord(c) < 128)
            cjk += sum(1 for c in ch if "\u4e00" <= c <= "\u9fff")
            punct += sum(1 for c in ch if c in "，。、；：！？（）“”《》")
            for i in range(len(txt) - 3):
                dup3[txt[i:i + 3]] += 1
            if off == 0:
                print(f"  --- {os.path.basename(sp)} 开头 ---")
                print("   " + txt[:260].replace("\n", " ⏎ ")[:520])
    print(f"  全零 token: {zeros:,} / {total:,} = {100*zeros/max(1,total):.2f}%")
    tot_ch = max(1, ascii_chars + cjk)
    print(f"  字符构成: ASCII {100*ascii_chars/tot_ch:.1f}% · CJK {100*cjk/tot_ch:.1f}%"
          f" · 中文标点 {punct:,} 个")
    if dup3:
        top = dup3.most_common(5)
        print(f"  最高频 3-gram: " + " · ".join(f"{k!r}×{v}" for k, v in top))


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    rows = load_log()
    last = loss_summary(rows)
    for b in FOCUS:
        peek_tokens(tok, b)
    print("\n== 对照桶 ==")
    for b in PEERS:
        peek_tokens(tok, b, n_bins=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
