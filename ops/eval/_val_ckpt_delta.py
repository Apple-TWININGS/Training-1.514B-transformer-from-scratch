# -*- coding: utf-8 -*-
"""两个 ckpt 在**固定 val 切片**上的 loss/PPL 差 + bootstrap 置信区间（2026-11-26）。

背景（另一个陈深的提醒）：小桶训练日志的中位数噪声很大（books_zh 晚窗口只有 24 条、
σ=0.62），不能用它判断桶变好/变坏。正确读法是固定 val 切片 + 报样本量 n + bootstrap
区间；切片 token 太少时，差异仍会落在噪声里。

做法：
  · 每个桶取固定的一段 token（默认各 1M），按 2048 窗切成 n 个窗口；
  · 分别用 ckpt A / B 算每个窗口的交叉熵，得到逐窗差值；
  · 报：A/B 的 loss 与 PPL、逐窗差值的均值、bootstrap 95% CI、n 窗口数；
  · CI 跨 0 → 结论「不可区分」。

用法（002，GPU 空闲的 10 分钟窗口里跑）：
  python ops/eval/_val_ckpt_delta.py \
      --a /root/autodl-tmp/ckpt_31b_v2/resume93/resume93_latest.pt \
      --b /root/autodl-tmp/ckpt_100p/base100p.pt \
      --bins books_zh,ultrafine_zh --tokens-per-bucket 1000000
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500  # noqa: E402

STRIP = ("module.", "_orig_mod.")
ROOT = pathlib.Path("/root/autodl-tmp/corpus-v21")


def strip(k: str) -> str:
    changed = True
    while changed:
        changed = False
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]; changed = True
    return k


def load_model(path: str, seq: int = 2048):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    sd = {strip(k): v for k, v in ck["model"].items()}
    arch = ck["arch"]
    m = GPT500(vocab=ck["vocab"], modern=arch.get("modern", True), tie=True, **arch)
    m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    return m.eval().cuda(), ck.get("meta") or {}


def load_slice(bucket: str, tokens: int, seq: int) -> torch.Tensor:
    """从桶的 bin 末尾取一段固定 token（不随机、可复现）。"""
    files = sorted(glob.glob(str(ROOT / bucket / "*.bin")))
    arrs = []
    total = 0
    for f in reversed(files):          # 从后往前取，够 tokens 就停
        a = np.fromfile(f, dtype=np.uint16)
        if a.size == 0:
            continue
        arrs.append(a)
        total += a.size
        if total >= tokens:
            break
    data = np.concatenate(list(reversed(arrs)))[-tokens:]
    return torch.from_numpy(data.astype(np.int64)).cuda()


@torch.no_grad()
def window_losses(model, data: torch.Tensor, seq: int) -> np.ndarray:
    n = data.numel() // seq
    out = []
    for i in range(n):
        x = data[i * seq:(i + 1) * seq].unsqueeze(0)
        y = data[i * seq + 1:(i + 1) * seq + 1]
        if y.numel() != seq:
            break
        logits = model(x)
        out.append(float(F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))))
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="旧 ckpt（如 93%）")
    ap.add_argument("--b", required=True, help="新 ckpt（如 100%）")
    ap.add_argument("--bins", default="books_zh,ultrafine_zh")
    ap.add_argument("--tokens-per-bucket", type=int, default=1_000_000)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", default="/root/autodl-tmp/eval/val_ckpt_delta.json")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    ma, meta_a = load_model(a.a, a.seq)
    mb, meta_b = load_model(a.b, a.seq)
    print(f"A: {a.a} (step {meta_a.get('step')}) | B: {a.b} (step {meta_b.get('step')})", flush=True)
    res = {}
    for bucket in [x.strip() for x in a.bins.split(",") if x.strip()]:
        try:
            data = load_slice(bucket, a.tokens_per_bucket, a.seq)
        except Exception as ex:
            print(f"  {bucket}: 跳过（{str(ex)[:60]}）", flush=True)
            continue
        la = window_losses(ma, data, a.seq)
        lb = window_losses(mb, data, a.seq)
        n = min(la.size, lb.size)
        la, lb = la[:n], lb[:n]
        diff = lb - la
        boots = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(a.boot)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rec = {
            "bucket": bucket, "tokens": int(data.numel()), "windows": int(n),
            "loss_a": round(float(la.mean()), 4), "loss_b": round(float(lb.mean()), 4),
            "ppl_a": round(float(np.exp(la.mean())), 3), "ppl_b": round(float(np.exp(lb.mean())), 3),
            "delta": round(float(diff.mean()), 4),
            "delta_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "significant": bool(lo > 0 or hi < 0),
        }
        res[bucket] = rec
        print(f"  {bucket}: n={n} 窗 / {rec['tokens']/1e6:.2f}M tok | "
              f"loss {rec['loss_a']}→{rec['loss_b']} (Δ{rec['delta']:+.4f}, "
              f"95%CI [{lo:+.4f}, {hi:+.4f}]) {'显著' if rec['significant'] else '不可区分'}",
              flush=True)
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"a": a.a, "b": a.b, "seq": a.seq, "results": res},
                            ensure_ascii=False, indent=1), encoding="utf-8")
    print("写出", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
