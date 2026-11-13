# -*- coding: utf-8 -*-
"""563k vs 500k 分桶验证：定位 val 上涨来自哪些桶（2026-11-14 01:00）"""
from __future__ import annotations

import collections
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/repo")
from ops.eval.rep_check import load_model  # noqa: E402

VAL_BIN = "/root/autodl-tmp/val/v21b/val.bin"
VAL_INDEX = "/root/autodl-tmp/val/v21b/val_index_clean.json"
SEQ = 512
WINDOWS = 20
BUCKETS = ["zh_web", "books_zh", "en_other", "code", "math", "novel"]
CKPTS = [
    ("500k", "/root/autodl-tmp/ckpt_31b_v2/vault/resume_000500400.pt"),
    ("563k", "/root/autodl-tmp/ckpt_31b_v2/latest.pt"),
]


@torch.no_grad()
def win_loss(model, data, off):
    x = torch.from_numpy(np.asarray(data[off:off + SEQ]).astype("int64")).unsqueeze(0).cuda()
    y = torch.from_numpy(np.asarray(data[off + 1:off + 1 + SEQ]).astype("int64")).unsqueeze(0).cuda()
    logits = model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    return float(torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)).float(), y.view(-1)))


def main():
    torch.set_num_threads(min(48, os.cpu_count() or 8))
    idx = json.load(open(VAL_INDEX, encoding="utf-8"))
    data = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    by = collections.defaultdict(list)
    for d in idx:
        off = int(d.get("off", 0))
        if d.get("bucket") in BUCKETS and int(d.get("n_tokens", 0)) > SEQ + 2 \
                and 0 <= off < len(data) - SEQ - 2:
            by[d["bucket"]].append(off)
    rng = np.random.default_rng(1)
    wins = {b: [spans[rng.integers(0, len(spans))] for _ in range(WINDOWS)]
            for b, spans in by.items()}
    print("桶窗口数:", {b: len(v) for b, v in wins.items()}, flush=True)

    out = {}
    for tag, ck in CKPTS:
        if not os.path.isfile(ck):
            print("跳过", tag, "（缺 ckpt）", flush=True)
            continue
        t0 = time.time()
        m = load_model(ck, "cuda", 10)
        m = (m[0] if isinstance(m, tuple) else m).eval()
        per = {}
        for b, offs in wins.items():
            ls = [win_loss(m, data, o) for o in offs]
            per[b] = float(np.mean(ls))
        out[tag] = per
        print(f"{tag}: " + " · ".join(f"{b} {v:.3f}" for b, v in per.items())
              + f"  （{time.time()-t0:.0f}s）", flush=True)
        del m
        torch.cuda.empty_cache()

    if len(out) == 2:
        a, b = out["500k"], out["563k"]
        print("\n=== 563k − 500k ===")
        for k in a:
            print(f"  {k:<12}{a[k]:.3f} → {b[k]:.3f}  （{b[k]-a[k]:+.3f}）")
    json.dump(out, open("/root/_val_bucket_563k.json", "w"), indent=1)


if __name__ == "__main__":
    main()
