# -*- coding: utf-8 -*-
"""证明 checkpoint 里到底存了什么：能不能真续训由它决定。"""
import torch

P = "/root/autodl-tmp/ckpt_31b_v2/latest.pt"
ck = torch.load(P, map_location="cpu", weights_only=False, mmap=True)
print("keys        =", list(ck.keys()))
print("step        =", ck.get("step"))
print("tokens_seen =", ck.get("tokens_seen"))
print("arch        =", ck.get("arch"))
o = ck.get("opt") or {}
st = o.get("state") or {}
print("opt.state 条目数 =", len(st), "（Adam 的 m/v 都在，才能续训）")
if st:
    k0 = next(iter(st))
    print("  示例 param", k0, "的字段：", sorted(st[k0].keys()))
print("model 张量数 =", len(ck.get("model") or {}))
