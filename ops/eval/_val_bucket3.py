# -*- coding: utf-8 -*-
"""三个桶的验证集 loss：mnbvc_clean / zh_web / books_zh（2026-11-13）

为什么只测三个：训练日志里 mnbvc_clean 的 batch loss 从 2.12（换桶前）一路涨到 4.09，
但那是**训练 batch**，受分片顺序、桶份额、当前 batch 难度影响。要判断"学会没学会"，
只能看**验证集上同分布的 loss**。

对比两个 ckpt：
  · latest_pre_mixchange_step348k.pt（换桶前，val 3.3338 的最优点）
  · latest.pt（当前，例如 527k）

判据：
  · 当前 < 348k        → 在学，batch loss 高是数据变难
  · 当前 ≈ 348k（±0.03）→ 平台
  · 当前 > 348k +0.05   → 真退化，要动 mix
"""
from __future__ import annotations

import collections
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/repo")
from ops.eval.rep_check import load_model  # noqa: E402

VAL_BIN = "/root/autodl-tmp/val/v21b/val.bin"
VAL_INDEX = "/root/autodl-tmp/val/v21b/val_index_clean.json"
BUCKETS = ["mnbvc_clean", "zh_web", "books_zh"]
SEQ = 256
WINDOWS = 12
CKPTS = [
    ("348k_换桶前", "/root/autodl-tmp/ckpt_31b_v2/latest_pre_mixchange_step348k.pt"),
    ("当前", "/root/autodl-tmp/ckpt_31b_v2/latest.pt"),
]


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
    torch.set_num_threads(min(48, __import__("os").cpu_count() or 8))
    idx = json.load(open(VAL_INDEX, encoding="utf-8"))
    data = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    by = collections.defaultdict(list)
    for d in idx:
        off = int(d.get("off", 0))
        if d.get("bucket") in BUCKETS and int(d.get("n_tokens", 0)) > SEQ + 2 \
                and 0 <= off < len(data) - SEQ - 2:
            by[d["bucket"]].append(off)
    rng = np.random.default_rng(0)
    windows = {b: [spans[rng.integers(0, len(spans))] for _ in range(min(WINDOWS, len(spans)))]
               for b, spans in by.items()}
    print(f"val.bin {len(data):,} token · " +
          " · ".join(f"{b}:{len(windows.get(b, []))} 窗" for b in BUCKETS), flush=True)

    out = {}
    for tag, ck in CKPTS:
        t0 = time.time()
        model = load_model(ck, "cpu", 0)
        model = (model[0] if isinstance(model, tuple) else model).eval().float()
        print(f"\n=== {tag}（载入 {time.time()-t0:.0f}s）===", flush=True)
        per = {}
        for b in BUCKETS:
            offs = windows.get(b) or []
            if not offs:
                continue
            ls = [window_loss(model, data, o) for o in offs]
            per[b] = sum(ls) / len(ls)
            print(f"  {b:<14}{per[b]:.3f}  （{min(ls):.3f}–{max(ls):.3f}）", flush=True)
        out[tag] = per
        del model

    print("\n=== 对比 ===")
    print(f"{'桶':<14}{'348k':>9}{'当前':>9}{'Δ':>8}  判定")
    verdict = {}
    a, b_ = out.get("348k_换桶前", {}), out.get("当前", {})
    for k in BUCKETS:
        if k not in a or k not in b_:
            continue
        d = b_[k] - a[k]
        if d < -0.01:
            v = "在学 ✅"
        elif d <= 0.03:
            v = "平台 🟡"
        else:
            v = "退化 ⚠️"
        verdict[k] = (a[k], b_[k], d, v)
        print(f"{k:<14}{a[k]:>9.3f}{b_[k]:>9.3f}{d:>+8.3f}  {v}")
    json.dump({"per_ckpt": out, "verdict": {k: list(v) for k, v in verdict.items()}},
              open("/root/_val_bucket3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 /root/_val_bucket3.json")


if __name__ == "__main__":
    main()
