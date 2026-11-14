# -*- coding: utf-8 -*-
"""算清「清洗 7.5B token」到底多少成本（2026-11-14 22:35）

两条路：
  A. 字节级检测（不解码）：看 tokenizer 里有没有 "<0xEF>" 这类 byte token，
     有的话用 numpy 直接数 token id，成本 ≈ 读盘时间。
  B. 解码检测：tokenizer.decode 后按字符分类，实测吞吐再外推 7.5B。
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
ROOT = pathlib.Path("/root/autodl-tmp/corpus-v21")

tok = Tokenizer.from_file(TOK)
vocab = tok.get_vocab()

#: A) 有没有 byte token
byte_tokens = [t for t in vocab if t.startswith("<0x") and t.endswith(">")]
print(f"词表里 byte token：{len(byte_tokens)} 个 · 例 {byte_tokens[:4]}")
for probe in ("\ufffd", "\x00"):
    ids = tok.encode(probe).ids
    names = [tok.id_to_token(i) for i in ids]
    print(f"  {probe!r} → ids {ids} → {names}")

#: B) 解码吞吐实测
f = sorted((ROOT / "dl_code").glob("*.bin"))[0]
a = np.memmap(f, dtype=np.uint16, mode="r")
n = 2_000_000
ids = np.asarray(a[:n]).astype(int).tolist()
t0 = time.time()
_ = tok.decode(ids)
dt = time.time() - t0
print(f"\n解码吞吐：{n/dt/1e6:.2f} M token/s（{n:,} token 用了 {dt:.2f}s）")
per_gb = 7_500_000_000 / (n / dt) / 60
print(f"  → 7.5B token 全解码约 {per_gb:.1f} 分钟（单线程）")

#: 磁盘读写估算
total_bytes = sum(p.stat().st_size for p in (ROOT / "dl_code").glob("*.bin"))
total_bytes += sum(p.stat().st_size for p in (ROOT / "dl_code2").glob("*.bin"))
print(f"\n数据量：{total_bytes/1024**3:.1f} GB（读一遍）· 清洗后写 ≈ 同样大小")

#: A 路成本：纯 numpy 扫描
t0 = time.time()
n2 = 0
for i in range(0, min(len(a), 40_000_000), 1_000_000):
    chunk = np.asarray(a[i:i + 1_000_000])
    n2 += int((chunk == 0).sum())
dt2 = time.time() - t0
print(f"numpy 扫 40M token 用时 {dt2:.2f}s → 7.5B 约 {7.5e9/4e7*dt2/60:.1f} 分钟")
