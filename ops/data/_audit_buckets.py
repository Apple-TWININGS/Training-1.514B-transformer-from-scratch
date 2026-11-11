# -*- coding: utf-8 -*-
"""全桶审计（只读）：桶内重复、跨桶重复、以及质量指标。

方法：每个桶随机抽 3 个分片的若干窗口（约 6M token/桶），
  ① 段级指纹（每段前 40 汉字 sha1 前 8 字节）→ 桶内重复率
  ② 桶间指纹交集 → 跨桶重复率（估）
  ③ 质量：汉字占比 / 半角标点占比 / 繁体占比 / OCR 噪声段占比 / 换行密度

输出一张表，用于决定「哪些桶需要重新清洗」。
"""
import collections
import glob
import hashlib
import os
import random
import re

import numpy as np
from tokenizers import Tokenizer

ROOT = "/root/autodl-tmp/corpus-v21"
TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
WIN = 1 << 19          # 每个窗口 512K token
N_WIN = 4              # 每桶 4 个窗口 ≈ 2M token
random.seed(20261111)

CJK = re.compile(r"[\u4e00-\u9fff]")
FULL = "，。、；：！？（）《》“”‘’"
ASCII_P = ",.;:!?()"
TRAD = re.compile(r"[們這個說國學對時間發現點會來後裡麼與為還能從]")
OCR = re.compile(r"□|■|\?{6,}")
EOS = 1

buckets = sorted(d for d in os.listdir(ROOT)
                 if os.path.isdir(os.path.join(ROOT, d)))
print(f"桶数 {len(buckets)}")

sets = {}
stats = {}
for b in buckets:
    bins = sorted(glob.glob(os.path.join(ROOT, b, "*.bin")))
    if not bins:
        print(f"  {b:16s} 无分片")
        continue
    picks = random.sample(bins, min(3, len(bins)))
    fps = set()
    n_para = n_dup = 0
    agg = collections.Counter()
    for p in picks:
        try:
            size = os.path.getsize(p)
            n = size // 2
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            for _ in range(N_WIN):
                st = random.randint(0, max(1, n - WIN))
                ids = np.asarray(mm[st:st + WIN]).astype(np.int64).tolist()
                txt = TOK.decode(ids)
                for para in txt.split("\n"):
                    L = len(para)
                    if L < 60:
                        continue
                    n_para += 1
                    c = "".join(CJK.findall(para))[:40]
                    if len(c) < 24:
                        continue
                    h = int.from_bytes(hashlib.sha1(c.encode()).digest()[:8], "little")
                    if h in fps:
                        n_dup += 1
                    else:
                        fps.add(h)
                    agg["cjk"] += len(CJK.findall(para)) / L
                    agg["full"] += sum(para.count(ch) for ch in FULL) / L
                    agg["ascii"] += sum(para.count(ch) for ch in ASCII_P) / L
                    agg["trad"] += len(TRAD.findall(para)) / L
                    agg["nl"] += para.count("\n") / L
                    agg["ocr"] += 1 if OCR.search(para) else 0
            del mm
        except Exception as e:                       # noqa: BLE001
            print(f"  {b} 读取失败 {e}")
    sets[b] = fps
    k = max(1, n_para)
    stats[b] = dict(n_para=n_para, dup=n_dup / k,
                    cjk=agg["cjk"] / k, full=agg["full"] / k, ascii=agg["ascii"] / k,
                    trad=agg["trad"] / k, nl=agg["nl"] / k, ocr=agg["ocr"] / k)

print(f"\n{'bucket':16s} {'段数':>7} {'桶内重复':>8} {'汉字':>6} {'全角':>7} {'半角':>7} {'繁体':>7} {'OCR段':>7}")
for b, s in sorted(stats.items(), key=lambda kv: -kv[1]["dup"]):
    print(f"{b:16s} {s['n_para']:7d} {100*s['dup']:7.2f}% {s['cjk']:6.2f} "
          f"{s['full']:7.4f} {s['ascii']:7.4f} {100*s['trad']:6.2f}% {100*s['ocr']:6.2f}%")

print("\n== 跨桶重复（交集 / 较小集合） ==")
pairs = []
ks = [b for b in sets if len(sets[b]) > 100]
for i, a in enumerate(ks):
    for b in ks[i + 1:]:
        inter = len(sets[a] & sets[b])
        if inter < 20:
            continue
        base = min(len(sets[a]), len(sets[b]))
        pairs.append((inter / base, a, b, inter, base))
for r, a, b, inter, base in sorted(pairs, reverse=True)[:20]:
    print(f"  {a:14s} ∩ {b:14s} {100*r:6.2f}%  ({inter:,}/{base:,})")
