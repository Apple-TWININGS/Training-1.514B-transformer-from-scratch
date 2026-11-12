# -*- coding: utf-8 -*-
"""检查清洗后的桶有没有坏数据（2026-11-12 21:1x）

背景：分桶 val loss 显示 **12 个桶全部上涨**（code +1.29、stem +1.34、math +1.16），
这是"真退化"而不是"验证集错配"。全桶一起退化，最常见的原因是**训练数据里混进了坏样本**
（长零段、错位、乱码），模型被拉去预测垃圾。

检查项：
  ① 每个桶抽 3 个窗口，统计全零 token 占比、重复 token 占比
  ② 解码出来看是不是人话
  ③ 和清洗前的备份对比（_pre_clean_backup）
"""
from __future__ import annotations

import glob
import io
import json
import os

import numpy as np

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
BUCKETS = {
    "mnbvc_clean": "/root/autodl-tmp/corpus-v21/mnbvc_clean",
    "ultrafine_zh": "/root/autodl-tmp/corpus-v21/ultrafine_zh",
    "books_zh": "/root/autodl-tmp/corpus-v21/books_zh",
    "zh_web": "/root/autodl-tmp/corpus-v21/zh_web",
    "code": "/root/autodl-tmp/corpus-v21/code",
}
PRE = "/root/autodl-tmp/corpus-v21/_pre_clean_backup"


def describe(path, tok, n=3, span=2000):
    d = np.memmap(path, dtype=np.uint16, mode="r")
    print(f"  {os.path.basename(path)} · {len(d):,} token")
    for i in range(n):
        off = (len(d) // (n + 1)) * (i + 1)
        w = np.asarray(d[off:off + span])
        zeros = float((w == 0).mean())
        #: 最长连续相同值
        longest = 1
        cur = 1
        for j in range(1, len(w)):
            if w[j] == w[j - 1]:
                cur += 1
                longest = max(longest, cur)
            else:
                cur = 1
        txt = tok.decode(w.tolist())[:120].replace("\n", "\\n")
        print(f"    off={off:>10,} 零占比 {zeros:.2%} 最长同值 {longest}  {txt}")


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    for name, d in BUCKETS.items():
        print(f"\n=== {name} ===")
        if not os.path.isdir(d):
            print("  ⚠️ 不存在")
            continue
        files = sorted(glob.glob(os.path.join(d, "*.bin")))
        if not files:
            print("  ⚠️ 没有 .bin")
            continue
        for f in files[:2]:
            describe(f, tok)
        #: 和清洗前对比
    if os.path.isdir(PRE):
        print(f"\n=== 清洗前备份 {PRE} ===")
        for sub in sorted(os.listdir(PRE))[:4]:
            files = sorted(glob.glob(os.path.join(PRE, sub, "*.bin")))
            if files:
                print(f"\n  [{sub}]")
                describe(files[0], tok, n=1)


if __name__ == "__main__":
    main()
