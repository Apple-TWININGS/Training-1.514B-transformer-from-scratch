# -*- coding: utf-8 -*-
"""按桶算 val loss（决定性诊断：区分「数据分布变了」和「模型真的退化」）

做法：读 val_index_clean.json 的文档区间 → 按 bucket 分组 → 每个桶抽同样多窗口算 loss。
比较 348k（换 mix 前）与 483k（现在）：
  · 所有桶都涨 → 真退化
  · 只有部分桶涨/跌 → 是 mix 与 val 的分布错配
"""
from __future__ import annotations

import collections
import io
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/root/repo")
from ops.eval.rep_check import load_model  # noqa: E402

VAL_BIN = "/root/autodl-tmp/val/v21b/val.bin"
VAL_INDEX = "/root/autodl-tmp/val/v21b/val_index_clean.json"
SEQ = 512
PER_BUCKET = 10          #: 每桶抽多少个窗口


def main():
    ckpts = sys.argv[1:] or ["/root/autodl-tmp/ckpt_31b_v2/latest.pt"]
    idx = json.load(io.open(VAL_INDEX, encoding="utf-8"))
    print("index 类型:", type(idx).__name__, "长度", len(idx))
    if isinstance(idx, list):
        print("样例:", json.dumps(idx[0], ensure_ascii=False)[:200])
    data = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    print(f"val.bin {len(data):,} token")

    #: 按 bucket 归并区间
    by_bucket = collections.defaultdict(list)
    if isinstance(idx, list):
        for d in idx:
            b = d.get("bucket") or d.get("profile") or "?"
            s = int(d.get("off", 0))
            e = s + int(d.get("n_tokens", 0))
            if e - s > SEQ + 2:
                by_bucket[b].append((s, e))
    print("桶:", {k: len(v) for k, v in sorted(by_bucket.items(), key=lambda kv: -len(kv[1]))})

    rng = np.random.default_rng(0)
    windows = {}
    for b, spans in by_bucket.items():
        ws = []
        for _ in range(PER_BUCKET):
            s, e = spans[rng.integers(0, len(spans))]
            off = int(rng.integers(0, max(1, e - s - SEQ - 2)))
            ws.append(s + off)
        windows[b] = ws

    for ck in ckpts:
        out = load_model(ck, "cuda", 7.5)
        model = out[0] if isinstance(out, tuple) else out
        model.eval()
        print(f"\n=== {ck.split('/')[-1]} ===")
        tot = []
        for b, ws in sorted(windows.items()):
            losses = []
            for off in ws:
                x = torch.from_numpy(data[off:off + SEQ].astype("int64")).unsqueeze(0).cuda()
                y = torch.from_numpy(data[off + 1:off + 1 + SEQ].astype("int64")).unsqueeze(0).cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    if isinstance(logits, tuple):
                        logits = logits[0]
                    loss = torch.nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)).float(), y.view(-1))
                losses.append(float(loss))
                tot.append(float(loss))
            print(f"  {b:<16}{np.mean(losses):.3f}  (n={len(losses)})")
        print(f"  {'总体':<16}{np.mean(tot):.3f}")


if __name__ == "__main__":
    main()
