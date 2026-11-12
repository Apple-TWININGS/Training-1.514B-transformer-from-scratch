# -*- coding: utf-8 -*-
"""按桶算 val loss（CPU 版）——GPU 被训练占满时的唯一可行路径

背景：训练常驻 68 GB，GPU 只剩 2.5 GB，fp32 载入 1.5B 要 7.7 GB → 必然 OOM。
CPU 上 1.5B fp32 约 6.7 GB 内存，seq 256 单窗前向约 10–20 s，66 窗约 15–25 分钟。
"""
from __future__ import annotations

import collections
import json
import os
import time

import numpy as np
import torch

import sys
sys.path.insert(0, "/root/repo")
from ops.eval.rep_check import load_model  # noqa: E402

VAL_BIN = "/root/autodl-tmp/val/v21b/val.bin"
VAL_INDEX = "/root/autodl-tmp/val/v21b/val_index_clean.json"
SEQ = 256
PER_BUCKET = 6


def get_model(path):
    out = load_model(path, "cpu", 0)
    m = out[0] if isinstance(out, tuple) else out
    return m.eval().float()


@torch.no_grad()
def window_loss(model, data, off):
    x = torch.from_numpy(data[off:off + SEQ].astype("int64")).unsqueeze(0)
    y = torch.from_numpy(data[off + 1:off + 1 + SEQ].astype("int64")).unsqueeze(0)
    logits = model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    return float(torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)).float(), y.view(-1)))


def main():
    torch.set_num_threads(min(64, os.cpu_count() or 8))
    idx = json.load(open(VAL_INDEX, encoding="utf-8"))
    data = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    print(f"val.bin {len(data):,} token", flush=True)
    by = collections.defaultdict(list)
    for d in idx:
        off = int(d.get("off", 0))
        if int(d.get("n_tokens", 0)) > SEQ + 2 and 0 <= off < len(data) - SEQ - 2:
            by[d["bucket"]].append(off)
    rng = np.random.default_rng(0)
    windows = {b: [spans[rng.integers(0, len(spans))] for _ in range(PER_BUCKET)]
               for b, spans in by.items() if len(spans) > 0}
    print(f"桶 {len(windows)} 个 · 每桶 {PER_BUCKET} 窗 · CPU 线程 {torch.get_num_threads()}", flush=True)

    results = {}
    for ck in ["/root/autodl-tmp/ckpt_31b_v2/latest_pre_mixchange_step348k.pt",
               "/root/autodl-tmp/ckpt_31b_v2/latest.pt"]:
        t0 = time.time()
        model = get_model(ck)
        print(f"\n=== {ck.split('/')[-1]}（载入 {time.time()-t0:.0f}s）===", flush=True)
        per = {}
        for b, offs in sorted(windows.items()):
            ls = [window_loss(model, data, o) for o in offs]
            per[b] = sum(ls) / len(ls)
            print(f"  {b:<18}{per[b]:.3f}", flush=True)
        results[ck] = per
        del model

    print("\n=== 变化（348k → 现在）===")
    a, c = results[list(results)[0]], results[list(results)[1]]
    ups = downs = 0
    for b in a:
        d = c[b] - a[b]
        flag = "↑" if d > 0.02 else ("↓" if d < -0.02 else "=")
        if d > 0.02:
            ups += 1
        elif d < -0.02:
            downs += 1
        print(f"  {b:<18}{a[b]:.3f} → {c[b]:.3f}  {d:+.3f} {flag}")
    print(f"\n判定依据：涨 {ups} 个桶 · 跌 {downs} 个桶")
    print("  全部/大多数上涨 → B（真退化）；只部分涨 → A（验证集与训练分布错配）")


if __name__ == "__main__":
    main()
