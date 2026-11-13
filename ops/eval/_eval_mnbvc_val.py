# -*- coding: utf-8 -*-
"""用独立 mnbvc 验证集测三个 ckpt（2026-11-13 17:20）

配合 ops/eval/_build_mnbvc_val.py 产出的 val_mnbvc.bin + index.json。
判据：当前 vs 500k（清洗后）—— 降 = 仍在学。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/repo")
from ops.eval.rep_check import load_model  # noqa: E402

VAL = "/root/autodl-tmp/val/mnbvc/val_mnbvc.bin"
IDX = "/root/autodl-tmp/val/mnbvc/index.json"
SEQ = 1024
N = 40
CKPTS = [
    ("348k_换桶前", "/root/autodl-tmp/ckpt_31b_v2/latest_pre_mixchange_step348k.pt"),
    ("500k_清洗后", "/root/autodl-tmp/ckpt_31b_v2/vault/resume_000500400.pt"),
    ("当前", "/root/autodl-tmp/ckpt_31b_v2/latest.pt"),
]


@torch.no_grad()
def loss_of(model, data, off, seq):
    x = torch.from_numpy(np.asarray(data[off:off + seq]).astype("int64")).unsqueeze(0)
    y = torch.from_numpy(np.asarray(data[off + 1:off + 1 + seq]).astype("int64")).unsqueeze(0)
    logits = model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    return float(torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)).float(), y.view(-1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--windows", type=int, default=N)
    a = ap.parse_args()

    if not os.path.isfile(VAL):
        raise SystemExit("先跑 ops/eval/_build_mnbvc_val.py")
    idx = json.load(open(IDX, encoding="utf-8"))[: a.windows]
    data = np.memmap(VAL, dtype=np.uint16, mode="r")
    torch.set_num_threads(min(48, os.cpu_count() or 8))

    out = {}
    for tag, ck in CKPTS:
        if not os.path.isfile(ck):
            print(f"跳过 {tag}（缺 {ck}）")
            continue
        t0 = time.time()
        model = load_model(ck, a.device, 0)
        model = (model[0] if isinstance(model, tuple) else model).eval().float()
        ls = [loss_of(model, data, int(d["off"]), SEQ) for d in idx]
        out[tag] = sum(ls) / len(ls)
        print(f"  {tag:<12}{out[tag]:.3f}  （{min(ls):.3f}–{max(ls):.3f}，载入 {time.time()-t0:.0f}s）",
              flush=True)
        del model

    print("\n=== mnbvc_clean 验证（独立集，40 窗 × 1024）===")
    print(f"{'ckpt':<14}{'val loss':>10}")
    for k, v in out.items():
        print(f"{k:<14}{v:>10.3f}")
    if "500k_清洗后" in out and "当前" in out:
        d = out["当前"] - out["500k_清洗后"]
        verdict = "仍在学 ✅" if d < -0.01 else ("平台 🟡" if d <= 0.03 else "退化 ⚠️")
        print(f"\n当前 − 500k = {d:+.3f} → {verdict}")
    json.dump(out, open("/root/_val_mnbvc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
