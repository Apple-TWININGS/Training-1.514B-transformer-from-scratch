# -*- coding: utf-8 -*-
"""对**已 token 化的桶**做清洗重建：桶内去重 + 跨桶去重 + 质量过滤 + 标点归一。

输入：某个 profile 目录下的 *.bin（uint16, EOS=1, 65k）
输出：新目录下的干净 bins（每片 ~120M token）

规则（每一条都对应审计里发现的问题）：
  · 桶内：段级指纹去重（audit 显示 annual_report 18.5%、ultrafine 7.9% 重复）
  · 跨桶：对 /root/_ref_bloom.npy（books/wiki/law/qa/novel… 共 1960 万段）做布隆查重
  · 质量：非中英数字/常用标点 >5% 丢；汉字 <30 或汉字占比 <18% 丢；□■/连续问号丢
  · 标点：中文段半角 , . ; : ! ? ( ) → 全角
  · 长度：段 <60 字丢；每 ~2048 token 插一个 EOS（保持文档边界）
"""
import argparse
import glob
import hashlib
import os
import re
import time

import numpy as np
from tokenizers import Tokenizer

TOK = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
BLOOM = "/root/_ref_bloom.npy"
EOS = 1
OUT_TOKENS = 120_000_000
M_BITS = 1 << 28
SALTS = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F,
                  0x165667B19E3779F9, 0x85EBCA77C2B2AE63], dtype=np.uint64)
CJK = re.compile(r"[\u4e00-\u9fff]")
BAD = re.compile(r"[^\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9\s，。、；：！？（）《》〈〉“”‘’…—·,.!?;:()\[\]\"'/%+\-]")
OCR = re.compile(r"□|■|\?{6,}")
HW = str.maketrans({",": "，", ".": "。", ";": "；", ":": "：", "!": "！", "?": "？",
                    "(": "（", ")": "）"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tag", default="x")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0, help="本进程最多产出多少 token")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    bloom = np.load(BLOOM) if os.path.exists(BLOOM) else None

    def in_bloom(hint):
        idx = np.uint64(hint)
        for i in range(4):
            hh = (idx * SALTS[i]) ^ (idx >> np.uint64(33 + i * 7))
            pos = int((hh >> np.uint64(6)) % np.uint64(M_BITS))
            if not ((int(bloom[pos >> 3]) >> (pos & 7)) & 1):
                return False
        return True

    bins = sorted(glob.glob(os.path.join(a.src, "*.bin")))
    bins = bins[a.offset:(a.offset + a.limit if a.limit else None)]
    print(f"[{a.tag}] {len(bins)} 个分片 · bloom={'yes' if bloom is not None else 'no'}", flush=True)

    seen = set()
    buf, shard, total = [], 0, 0
    chunks = []
    n_para = n_drop = n_dup_in = n_dup_cross = 0
    t0 = time.time()
    stop = False
    for p in bins:
        if stop:
            break
        try:
            mm = np.memmap(p, dtype=np.uint16, mode="r")
        except Exception:
            continue
        n = len(mm)
        step = 1 << 19
        for st in range(0, n, step):
            ids = np.asarray(mm[st:st + step]).astype(np.int64).tolist()
            txt = TOK.decode(ids)
            for para in txt.split("\n"):
                s = para.strip()
                L = len(s)
                if L < 60:
                    continue
                n_para += 1
                nc = len(CJK.findall(s))
                if nc < 30 or nc / L < 0.18:
                    n_drop += 1
                    continue
                if OCR.search(s):
                    n_drop += 1
                    continue
                if len(BAD.findall(s)) / L > 0.05:
                    n_drop += 1
                    continue
                c = "".join(CJK.findall(s))[:40]
                h = int.from_bytes(hashlib.sha1(c.encode()).digest()[:8], "little") if len(c) >= 24 else 0
                if h:
                    if h in seen:
                        n_dup_in += 1
                        continue
                    seen.add(h)
                    if bloom is not None and in_bloom(h):
                        n_dup_cross += 1
                        continue
                if nc / L > 0.3:
                    s = s.translate(HW)
                buf.append(s)
                if len(buf) >= 64:
                    out = []
                    for e in TOK.encode_batch(buf):
                        out.extend(e.ids)
                        out.append(EOS)
                    chunks.append(np.asarray(out, dtype=np.uint16))
                    buf = []
                    total += len(chunks[-1])
                    if total >= OUT_TOKENS:
                        arr = np.concatenate(chunks)
                        path = os.path.join(a.dst, f"{a.tag}{a.offset}_{shard:03d}.bin")
                        arr.tofile(path)
                        print(f"[{a.tag}] 写出 {path} · {len(arr)/1e6:.1f}M tok · "
                              f"段{n_para:,} 丢{n_drop:,} 桶内{n_dup_in:,} 跨桶{n_dup_cross:,} · "
                              f"{time.time()-t0:.0f}s", flush=True)
                        shard += 1
                        chunks, total = [], 0
                if a.max_tokens and total >= a.max_tokens:
                    stop = True
                    break
            print(f"[{a.tag}] {os.path.basename(p)} · {time.time()-t0:.0f}s · "
                  f"{total/1e6:.0f}M tok · 段{n_para:,} 丢{n_drop:,} 桶内{n_dup_in:,} 跨桶{n_dup_cross:,}", flush=True)
            if stop:
                break
        del mm
    if buf:
        out = []
        for e in TOK.encode_batch(buf):
            out.extend(e.ids)
            out.append(EOS)
        chunks.append(np.asarray(out, dtype=np.uint16))
    if chunks:
        arr = np.concatenate(chunks)
        arr.tofile(os.path.join(a.dst, f"{a.tag}{a.offset}_{shard:03d}.bin"))
        shard += 1
    print(f"[{a.tag}] DONE 片{shard} · 段{n_para:,} 丢{n_drop:,} 桶内{n_dup_in:,} 跨桶{n_dup_cross:,}", flush=True)


if __name__ == "__main__":
    main()
