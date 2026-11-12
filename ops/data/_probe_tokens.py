# -*- coding: utf-8 -*-
"""在 token 层查源片段是否已入库（比解码快得多）

方法：把探针字符串编码成 token id 序列，在 bin 里找这个子序列的精确出现。
  · 命中 → 该源已经 tokenize 进这个 profile
  · 全不中 → 该源没入库（可作 v2.0 的新 token）
"""
from __future__ import annotations

import glob
import io
import json
import os
import sys
from collections import Counter

import numpy as np

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
ROOT = "/root/autodl-tmp"
CHUNK = 50_000_000
PROFILES = sys.argv[1:] or ["corpus-v21/mnbvc_clean", "corpus-v21/dl_wiki_zh",
                            "corpus-v21/ultrafine_zh", "corpus-v21/qa"]


def search(profile_dir: str, keys: dict) -> Counter:
    """keys: {类别: [token_id 列表]}；返回每个类别命中次数。"""
    hit = Counter()
    files = sorted(glob.glob(os.path.join(profile_dir, "*.bin")))
    if not files:
        return hit
    arrs = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
    for i, arr in enumerate(arrs):
        n = len(arr)
        for start in range(0, n, CHUNK):
            chunk = np.asarray(arr[start:start + CHUNK])
            if len(chunk) < 4:
                continue
            for cat, ids in keys.items():
                ids = list(ids)
                if len(ids) < 4:
                    continue
                first = ids[0]
                #: 候选位置：第一个 token 匹配处
                pos = np.flatnonzero(chunk == first)
                for p in pos:
                    if p + len(ids) > len(chunk):
                        continue
                    if np.array_equal(chunk[p:p + len(ids)], np.array(ids, dtype=chunk.dtype)):
                        hit[cat] += 1
                        break        #: 每条探针在同一 chunk 只记一次
    return hit


def main():
    probes = json.load(io.open("/root/_zst_probe.json", encoding="utf-8"))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(TOK)
    keys = {}
    used = Counter()
    #: 每个类别取 6 条，编码成 token 序列
    for cat, items in probes.items():
        for s in items[:6]:
            used[cat] += 1
            keys[f"{cat}#{used[cat]}"] = tok.encode(s).ids
    print(f"探针 {len(keys)} 条（{len(used)} 类）", flush=True)
    cat_of = {k: k.split("#")[0] for k in keys}

    for prof in PROFILES:
        d = os.path.join(ROOT, prof)
        if not os.path.isdir(d):
            continue
        print(f"\n=== {prof} ===", flush=True)
        hit = search(d, keys)
        agg = Counter()
        for k, v in hit.items():
            if v:
                agg[cat_of[k]] += 1
        tot = Counter(cat_of.values())
        print("  " + " · ".join(f"{c}:{agg[c]}/{tot[c]}" for c in sorted(tot)), flush=True)


if __name__ == "__main__":
    main()
