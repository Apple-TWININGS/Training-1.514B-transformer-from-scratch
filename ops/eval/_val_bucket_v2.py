# -*- coding: utf-8 -*-
"""分桶验证（正确版）：直接从语料分片按索引读窗口，不再依赖 val.bin 偏移（2026-11-14 12:00）

旧脚本的 bug：拿语料偏移去索引 val.bin，只采到极少数窗口 → 撤回。
本版：对每个桶取 150 篇文档，从 (shard, off, n_tokens) 直接读 token，拼成该桶验证流。
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/repo")
from ops.eval.rep_check import load_model  # noqa: E402

IDX = "/root/autodl-tmp/val/v21b/val_index_clean.json"
SEQ = 1024
DOCS_PER_BUCKET = 150
CKPTS = [("500k", "/root/autodl-tmp/ckpt_31b_v2/vault/resume_000500400.pt"),
         ("590k", "/root/autodl-tmp/ckpt_31b_v2/vault/resume_000590350.pt")]
BUCKETS = ["zh_web", "books_zh", "novel", "code", "math", "en_other", "zh_pro", "wiki"]


def main():
    torch.set_num_threads(min(32, os.cpu_count() or 8))
    idx = json.load(open(IDX, encoding="utf-8"))
    by = collections.defaultdict(list)
    for x in idx:
        if x.get("bucket") in BUCKETS and int(x.get("n_tokens", 0)) >= SEQ + 8:
            by[x["bucket"]].append(x)

    rng = np.random.default_rng(11)
    cache = {}
    streams = {}
    for b in BUCKETS:
        docs = by.get(b, [])
        if not docs:
            continue
        pick = rng.choice(len(docs), size=min(DOCS_PER_BUCKET, len(docs)), replace=False)
        chunks = []
        for j in sorted(pick):
            x = docs[int(j)]
            shard = x["shard"]
            if shard not in cache:
                try:
                    cache[shard] = np.memmap(shard, dtype=np.uint16, mode="r")
                except Exception:
                    cache[shard] = None
            arr = cache[shard]
            if arr is None:
                continue
            o, n = int(x["off"]), int(x["n_tokens"])
            if o + n > len(arr):
                continue
            chunks.append(np.asarray(arr[o:o + n]).astype(np.int32))
        if chunks:
            streams[b] = np.concatenate(chunks)
            print(f"  {b:<10}{len(chunks):>4} 篇 · {len(streams[b])/1e6:.2f}M token", flush=True)

    out = {}
    for tag, ck in CKPTS:
        if not os.path.isfile(ck):
            print("缺", tag, ck, flush=True)
            continue
        m = load_model(ck, "cuda", 10)
        m = (m[0] if isinstance(m, tuple) else m).eval()
        per = {}
        with torch.no_grad():
            for b, arr in streams.items():
                offs = rng.integers(0, len(arr) - SEQ - 2, size=min(60, max(10, len(arr) // SEQ)))
                ls = []
                for o in offs:
                    x = torch.from_numpy(arr[o:o + SEQ].astype("int64")).unsqueeze(0).cuda()
                    y = torch.from_numpy(arr[o + 1:o + 1 + SEQ].astype("int64")).unsqueeze(0).cuda()
                    logits = m(x)
                    if isinstance(logits, tuple):
                        logits = logits[0]
                    ls.append(float(torch.nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)).float(), y.view(-1))))
                per[b] = float(np.mean(ls))
        out[tag] = per
        print(f"\n{tag}: " + " · ".join(f"{b} {v:.3f}" for b, v in per.items()), flush=True)
        del m
        torch.cuda.empty_cache()

    if len(out) == 2:
        a, b = out["500k"], out["590k"]
        print("\n=== 590k − 500k ===")
        for k in a:
            if k in b:
                print(f"  {k:<10}{a[k]:.3f} → {b[k]:.3f}  （{b[k]-a[k]:+.3f}）")
    json.dump(out, open("/root/_val_bucket_v2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
