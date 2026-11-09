#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""从完整存档里抽出 model-only 版本（给 SFT 用 / 给本地备份用）。

为什么：完整存档 18.16 GB，其中 model(bf16) ~3.0 GB、Adam 状态 ~12.1 GB。
SFT 只需要模型权重；优化器状态只有「从该点继续预训练」才用得上。
"""
import pathlib

import torch

SRC = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/ckpt_stable_step200200.pt")
DST = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/M1_5B_15p86_step200000_modelonly.pt")

print("读源:", SRC, flush=True)
blob = torch.load(SRC, map_location="cpu", weights_only=False)
small = {k: blob[k] for k in ("model", "arch", "vocab", "step", "tokens_seen") if k in blob}
print("保留键:", list(small.keys()), flush=True)
total = sum(v.numel() for v in small["model"].values() if hasattr(v, "numel"))
seen, real = set(), 0
for v in small["model"].values():
    if not hasattr(v, "numel"):
        continue
    sp = v.untyped_storage().data_ptr()
    if sp in seen:
        continue
    seen.add(sp)
    real += v.numel()
print("tensor 计数 %d · 按 storage 去重后 %d（应 = 1,513,627,776）" % (total, real),
      flush=True)

torch.save(small, DST)
mb = DST.stat().st_size / 2**20
print("写出 %s（%.1f MB）" % (DST, mb), flush=True)

#: 验证能读回
d2 = torch.load(DST, map_location="cpu", mmap=True, weights_only=False)
print("回读 ok · 键 %s · step %s · arch %s"
      % (list(d2.keys()), d2.get("step"), d2.get("arch")), flush=True)
