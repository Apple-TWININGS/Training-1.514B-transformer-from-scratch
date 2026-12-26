# -*- coding: utf-8 -*-
"""查两件事：① attention 到底走的是哪个内核 ② 预取/索引开销（2026-11-15 05:20）"""
from __future__ import annotations

import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "<HOME>/repo")
from research.pretrain500 import GPT500  # noqa: E402

print("torch", torch.__version__, "· cuda", torch.version.cuda)
print("GPU", torch.cuda.get_device_name(0))
print("flash_sdp_enabled:", torch.backends.cuda.flash_sdp_enabled())
print("mem_efficient_sdp_enabled:", torch.backends.cuda.mem_efficient_sdp_enabled())
print("math_sdp_enabled:", torch.backends.cuda.math_sdp_enabled())
try:
    print("cudnn_sdp_enabled:", torch.backends.cuda.cudnn_sdp_enabled())
except Exception as e:  # noqa: BLE001
    print("cudnn_sdp: n/a", e)

model = GPT500(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4,
               hidden=5120, max_seq=4096, modern=True, tie=True).cuda()
model = torch.compile(model)

x = torch.randint(0, 65536, (3, 4096), device="cuda")
y = torch.randint(0, 65536, (3, 4096), device="cuda")
opt = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True)

#: 先跑 3 步预热（编译）
for _ in range(3):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
torch.cuda.synchronize()

from torch.profiler import ProfilerActivity, profile  # noqa: E402

with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

rows = []
for evt in prof.key_averages():
    if evt.self_device_time_total > 0:
        rows.append((evt.self_device_time_total, evt.key))
rows.sort(reverse=True)
print("\n=== CUDA 内核 top 10（self time, µs）===")
for t, k in rows[:10]:
    print(f"  {t:>10.0f} µs  {k[:80]}")
attn = [k for _, k in rows if any(s in k.lower() for s in
                                 ("flash", "attention", "efficient", "cudnn", "mem_eff"))]
print("\n注意力相关内核：", attn[:6] if attn else "（没抓到名字里带 attention 的）")
