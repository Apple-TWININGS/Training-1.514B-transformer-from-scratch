# -*- coding: utf-8 -*-
"""验证 loss（便宜的过拟合监控）。

背景：训练器只用 `val_index_clean.json` 把验证篇从训练里**排除**，从不计算验证 loss，
所以「训练 loss 降、验证 loss 升」这个最经典的过拟合信号我们看不到。

做法：
  · 验证 token 流在 `/root/autodl-tmp/val/v21b/val.bin`（约 97M token，与训练同分布、已剔除重叠）
  · 从里面随机抽 N 个 window 算交叉熵
  · 模型载入复用 `ops/eval/rep_check.py` 的 `load_model`（fp32 + 显存上限，能和训练并存）

用法：
    python ops/eval/val_loss.py --ckpt .../latest.pt --n-batches 40 --batch 8 --seq 2048
    python ops/eval/val_loss.py --ckpt .../latest.pt --per-bucket   # 按桶报（读 val_index）
输出：stdout 一行摘要 + 追加到 /root/monitor/val/val_trend.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/repo")
from ops.eval.rep_check import load_model          # noqa: E402

VAL_BIN = "/root/autodl-tmp/val/v21b/val.bin"
VAL_INDEX = "/root/autodl-tmp/val/v21b/val_index_clean.json"
OUTDIR = pathlib.Path("/root/monitor/val")


def load_val(bin_path):
    a = np.asarray(np.memmap(bin_path, dtype=np.uint16, mode="r")).astype(np.int64)
    return a


def batches_from_stream(arr, n_batches, batch, seq, rng):
    """从验证流里切出 n_batches 个 (batch, seq+1) 的窗口。"""
    out = []
    need = batch * (seq + 1)          # 每行 seq+1 个 token（输入 seq、目标错一位）
    hi = len(arr) - need - 2
    for _ in range(n_batches):
        st = int(rng.integers(0, max(1, hi)))
        chunk = arr[st:st + need].reshape(batch, seq + 1)
        out.append(chunk)
    return out


@torch.no_grad()
def eval_batches(model, chunks, device, use_bf16=True):
    """逐行前向（micro=1），避免与训练抢显存时 OOM。

    注意：bf16 autocast 下算出的 loss 与 fp32 有 ~0.005 的偏差，
    但只要每次评测都用同一口径，**趋势**是可靠的。
    """
    tot_loss, tot_tok = 0.0, 0
    for c in chunks:
        for row in c:                        # 一行 = 一条 seq+1 的窗口
            x = torch.from_numpy(row[:-1]).unsqueeze(0).to(device)
            y = torch.from_numpy(row[1:]).unsqueeze(0).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(use_bf16 and device == "cuda")):
                logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
            tot_loss += float(loss) * y.numel()
            tot_tok += y.numel()
    return tot_loss / max(1, tot_tok), tot_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_31b_v2/latest.pt")
    ap.add_argument("--val", default=VAL_BIN)
    ap.add_argument("--n-batches", type=int, default=64)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=512, help="逐行前向，seq 太大会 OOM（训练占着 68GB）")
    ap.add_argument("--cap-gb", type=float, default=10.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--tag", default="")
    ap.add_argument("--fp32", action="store_true", help="关掉 bf16 autocast（更慢、更准）")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    arr = load_val(a.val)
    model, step, vocab, device = load_model(a.ckpt, a.device, a.cap_gb)
    chunks = batches_from_stream(arr, a.n_batches, a.batch, a.seq, rng)
    t0 = time.time()
    loss, ntok = eval_batches(model, chunks, device, use_bf16=not a.fp32)
    dt = time.time() - t0
    ppl = math.exp(min(20, loss))
    tag = a.tag or ("step_%08d" % step)
    print(f"=== val loss @ step {step:,} · {a.n_batches}×{a.batch}×{a.seq} = {ntok:,} token "
          f"· {dt:.1f}s ===")
    print(f"  val_loss {loss:.4f}   ppl {ppl:.2f}   bpc {loss/math.log(2):.4f}")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    csvp = OUTDIR / "val_trend.csv"
    new = not csvp.is_file()
    with csvp.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["step", "val_loss", "ppl", "bpc", "n_tokens", "secs", "tag"])
        w.writerow(["%d" % step, "%.4f" % loss, "%.2f" % ppl, "%.4f" % (loss / math.log(2)),
                    ntok, "%.1f" % dt, tag])
    print(f"  追加 {csvp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
