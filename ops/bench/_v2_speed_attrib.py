# -*- coding: utf-8 -*-
"""021 v2 训练速度归因基准（2026-12-02）

目的：把 15.3 s/step 拆成「纯计算」和「数据加载」两部分。
做法：同一模型、同一 batch 形状，
  A) 合成随机 token（不走 dataloader）
  B) 走真实 CappedShards
各跑 20 步（前 5 步丢弃），报告 s/step 与 tok/s。
"""
import contextlib
import os
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500, Shards, ce_loss  # noqa: E402

ARCH = dict(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120,
            max_seq=4096, modern=True, tie=True)
CKPT = "/root/autodl-tmp/resume93_latest.pt"
CORP = "/root/autodl-tmp/corpus-v2-46b"
BATCH, SEQ, ACCUM = 3, 4096, 8
TOKENS_PER_STEP = BATCH * SEQ * ACCUM * 2  # 2 ranks


def build():
    model = GPT500(**ARCH)
    obj = torch.load(CKPT, map_location="cpu")
    sd = obj.get("model", obj) if isinstance(obj, dict) else obj
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to("cuda:0", torch.bfloat16)
    if os.environ.get("TRAIN_COMPILE", "1") == "1":
        model = torch.compile(model)
    return model


def run(model, xb_fn, steps=20, warmup=5):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
    times = []
    for i in range(steps):
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        xb = xb_fn()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = ce_loss(model, xb)
        loss.backward()
        opt.step()
        if i >= warmup:
            times.append(time.time() - t0)
    mean = sum(times) / len(times)
    return mean, TOKENS_PER_STEP / mean


def main():
    model = build()
    print("compile:", os.environ.get("TRAIN_COMPILE", "1"), flush=True)

    rng = torch.Generator(device="cuda").manual_seed(0)
    t, tp = run(model, lambda: torch.randint(0, 65536, (BATCH, SEQ + 1),
                                             device="cuda", generator=rng))
    print(f"A 合成数据（纯计算）: {t:.2f} s/step · {tp/1000:.2f}k tok/s", flush=True)

    sh = Shards(CORP)
    prof = "new_zh" if "new_zh" in sh.profiles else next(iter(sh.profiles))
    import numpy as np
    g = np.random.default_rng(0)

    def real():
        arr = sh.batch(prof, BATCH, SEQ, g)
        t = arr if isinstance(arr, torch.Tensor) else torch.from_numpy(arr)
        return t.to("cuda", non_blocking=True).long()

    t2, tp2 = run(model, real)
    print(f"B 真实数据（含加载）: {t2:.2f} s/step · {tp2/1000:.2f}k tok/s", flush=True)
    print(f"→ 数据加载占比约 {max(0.0, (t2 - t) / max(t2, 1e-9) * 100):.0f}%", flush=True)


if __name__ == "__main__":
    main()
