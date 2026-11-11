# -*- coding: utf-8 -*-
"""MNBVC-clean → 65k bins（快版）。

关键改动（对比上一版逐段 sha1 + 逐字符过滤的慢实现）：
  · 文档级去重：用「每篇前 40 个汉字」的指纹打布隆（一篇只算 1 次 sha1，不是每段 1 次）
  · 过滤用预编译正则一次扫全段（C 速度），不再 Python 逐字符循环
  · 跳过 wiki.txt.zst：我们已有 wiki 桶（7.44%），MNBVC wiki 与它重叠最大，直接不用

输出：/root/autodl-tmp/new4/mnbvc_bins/mnbvc_{tag}_{NNN}.bin
"""
import argparse
import hashlib
import os
import re
import time

import numpy as np
import zstandard as zstd
from tokenizers import Tokenizer

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
SRC = "/root/autodl-tmp/new4/mnbvc_clean/out"
DST = "/root/autodl-tmp/new4/mnbvc_bins"
BLOOM = "/root/_ref_bloom.npy"
EOS = 1
OUT_TOKENS = 120_000_000
M_BITS = 1 << 28
SALTS = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F,
                  0x165667B19E3779F9, 0x85EBCA77C2B2AE63], dtype=np.uint64)
CJK = re.compile(r"[\u4e00-\u9fff]")
BAD = re.compile(r"[^\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9\s，。、；：！？（）《》“”‘’…—·,.!?;:()\[\]\"'/%+\-]")
OCR = re.compile(r"〇|①|②|③|④|⑤|□|■|\?{2,}|[A-Za-z]{18,}")
HW = str.maketrans({",": "，", ".": "。", ";": "；", ":": "：", "!": "！", "?": "？",
                    "(": "（", ")": "）"})


def cjk(p):
    return len(CJK.findall(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", required=True)
    ap.add_argument("--tag", default="x")
    ap.add_argument("--no-dedup", action="store_true")
    a = ap.parse_args()
    os.makedirs(DST, exist_ok=True)
    tk = Tokenizer.from_file(TOK)
    bloom = np.load(BLOOM) if (os.path.exists(BLOOM) and not a.no_dedup) else None

    def dup_doc(p):
        c = "".join(CJK.findall(p))[:40]
        if len(c) < 24:
            return False
        h = int.from_bytes(hashlib.sha1(c.encode()).digest()[:8], "little")
        idx = np.uint64(h)
        for i in range(4):
            hh = (idx * SALTS[i]) ^ (idx >> np.uint64(33 + i * 7))
            pos = int((hh >> np.uint64(6)) % np.uint64(M_BITS))
            if not ((int(bloom[pos >> 3]) >> (pos & 7)) & 1):
                return False
        return True

    dcp = zstd.ZstdDecompressor()
    t0 = time.time()
    buf, shard, total = [], 0, 0
    n_doc = n_skip = n_dedup = 0
    for fn in [f for f in a.files.split(",") if f]:
        path = os.path.join(SRC, fn)
        if not os.path.exists(path):
            print(f"[{a.tag}] 缺 {fn}", flush=True)
            continue
        with open(path, "rb") as f:
            r = dcp.stream_reader(f, read_size=1 << 23)
            carry = ""
            while True:
                chunk = r.read(1 << 23)
                if not chunk:
                    break
                s = carry + chunk.decode("utf-8", "ignore")
                docs = s.split("\n\n")
                carry = docs.pop() if docs else ""
                for d in docs:
                    n_doc += 1
                    d = d.strip()
                    L = len(d)
                    if L < 100:
                        n_skip += 1
                        continue
                    nc = cjk(d)
                    if nc < 40 or nc / L < 0.3:
                        n_skip += 1
                        continue
                    if OCR.search(d):
                        n_skip += 1
                        continue
                    if len(BAD.findall(d)) / L > 0.02:
                        n_skip += 1
                        continue
                    if bloom is not None and dup_doc(d):
                        n_dedup += 1
                        continue
                    d = d.translate(HW)
                    ids = []
                    for e in tk.encode_batch([d]):
                        ids.extend(e.ids)
                    ids.append(EOS)
                    buf.append(np.asarray(ids, dtype=np.uint16))
                    total += len(ids)
                    if total >= OUT_TOKENS:
                        shard = _flush(buf, shard, a.tag)
                        buf, total = [], 0
                el = max(1e-6, time.time() - t0)
                done = shard * OUT_TOKENS + total
                print(f"[{a.tag}] {fn} · {el:.0f}s · {done/1e6:.0f}M tok · {int(done/el):,} tok/s · "
                      f"docs{n_doc:,} skip{n_skip:,} dup{n_dedup:,}", flush=True)
        if carry.strip():
            n_doc += 1
            ids = []
            for e in tk.encode_batch([carry.strip()]):
                ids.extend(e.ids)
            ids.append(EOS)
            buf.append(np.asarray(ids, dtype=np.uint16))
            total += len(ids)
    if buf:
        _flush(buf, shard, a.tag)
    print(f"[{a.tag}] DONE · docs {n_doc:,} skip {n_skip:,} dup {n_dedup:,} · {time.time()-t0:.0f}s", flush=True)


def _flush(buf, shard, tag):
    arr = np.concatenate(buf)
    p = os.path.join(DST, f"mnbvc_{tag}_{shard:03d}.bin")
    arr.tofile(p)
    print(f"[{tag}] 写出 {p} · {len(arr)/1e6:.1f}M token", flush=True)
    return shard + 1


if __name__ == "__main__":
    main()
