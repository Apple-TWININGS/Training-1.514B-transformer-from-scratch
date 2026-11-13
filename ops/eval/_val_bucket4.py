# -*- coding: utf-8 -*-
"""三桶 + mnbvc_clean 专项验证（2026-11-13 12:00）

发现的问题：全局 val 索引里 **根本没有 mnbvc_clean 桶**（0 个窗口），
所以这个桶一年来只有训练 batch loss 可看。本脚本：
  ① 现造 mnbvc_clean 的验证窗（从该桶自己的 bin 尾部切，不碰训练用到的前段）
  ② 对 348k（换桶前）/ 500k（清洗后+降 lr 后）/ 当前 三个 ckpt 各测一遍
判据：只看 **清洗后** 的 ckpt（500k）与当前比较，才能判断"是否还在学"。
"""
from __future__ import annotations

import collections
import glob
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
MNBVC_DIR = "/root/autodl-tmp/corpus-v21/mnbvc_clean"
SEQ = 256
WINDOWS = 12
CKPTS = [
    ("348k_换桶前", "/root/autodl-tmp/ckpt_31b_v2/latest_pre_mixchange_step348k.pt"),
    ("500k_清洗后", "/root/autodl-tmp/ckpt_31b_v2/vault/resume_000500400.pt"),
    ("当前", "/root/autodl-tmp/ckpt_31b_v2/latest.pt"),
]


@torch.no_grad()
def window_loss(model, data, off):
    x = torch.from_numpy(np.asarray(data[off:off + SEQ]).astype("int64")).unsqueeze(0)
    y = torch.from_numpy(np.asarray(data[off + 1:off + 1 + SEQ]).astype("int64")).unsqueeze(0)
    logits = model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    return float(torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)).float(), y.view(-1)))


def build_mnbvc_windows():
    """从 mnbvc_clean 的 bin 尾部取若干窗（避开训练流可能读到的前段）。"""
    files = sorted(glob.glob(os.path.join(MNBVC_DIR, "*.bin")))
    if not files:
        return []
    rng = np.random.default_rng(0)
    offs = []
    for f in files:
        d = np.memmap(f, dtype=np.uint16, mode="r")
        n = len(d)
        if n < SEQ * 4:
            continue
        #: 每个文件取尾部最后 20% 区间的随机起点
        lo = int(n * 0.8)
        for _ in range(2):
            o = int(rng.integers(lo, n - SEQ - 2))
            offs.append((f, o))
    rng.shuffle(offs)
    return offs[:WINDOWS]


def main():
    torch.set_num_threads(min(48, os.cpu_count() or 8))
    idx = json.load(open(VAL_INDEX, encoding="utf-8"))
    data = np.memmap(VAL_BIN, dtype=np.uint16, mode="r")
    by = collections.defaultdict(list)
    for d in idx:
        off = int(d.get("off", 0))
        if d.get("bucket") in ("zh_web", "books_zh") and int(d.get("n_tokens", 0)) > SEQ + 2 \
                and 0 <= off < len(data) - SEQ - 2:
            by[d["bucket"]].append(off)
    rng = np.random.default_rng(0)
    windows = {b: [spans[rng.integers(0, len(spans))] for _ in range(WINDOWS)]
               for b, spans in by.items()}

    mn = build_mnbvc_windows()
    print(f"mnbvc_clean 自造窗 {len(mn)} 个（来自 {len({f for f, _ in mn})} 个分片尾部）", flush=True)

    out = {}
    for tag, ck in CKPTS:
        t0 = time.time()
        model = load_model(ck, "cpu", 0)
        model = (model[0] if isinstance(model, tuple) else model).eval().float()
        print(f"\n=== {tag}（载入 {time.time()-t0:.0f}s）===", flush=True)
        per = {}
        for b, offs in windows.items():
            ls = [window_loss(model, data, o) for o in offs]
            per[b] = sum(ls) / len(ls)
            print(f"  {b:<14}{per[b]:.3f}", flush=True)
        if mn:
            ls = []
            for f, o in mn:
                d = np.memmap(f, dtype=np.uint16, mode="r")
                ls.append(window_loss(model, d, o))
            per["mnbvc_clean"] = sum(ls) / len(ls)
            print(f"  {'mnbvc_clean':<14}{per['mnbvc_clean']:.3f}", flush=True)
        out[tag] = per
        del model

    print("\n=== 汇总 ===")
    buckets = ["zh_web", "books_zh", "mnbvc_clean"]
    print(f"{'桶':<14}{'348k':>9}{'500k':>9}{'当前':>9}{'当前-500k':>11}  判定")
    for b in buckets:
        row = [out.get(t, {}).get(b) for t in ("348k_换桶前", "500k_清洗后", "当前")]
        if any(v is None for v in row):
            continue
        d = row[2] - row[1]
        v = "仍在学 ✅" if d < -0.01 else ("平台 🟡" if d <= 0.03 else "退化 ⚠️")
        print(f"{b:<14}{row[0]:>9.3f}{row[1]:>9.3f}{row[2]:>9.3f}{d:>+11.3f}  {v}")
    json.dump(out, open("/root/_val_bucket4.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
