# -*- coding: utf-8 -*-
"""核对 16% 存档的架构与参数：tie 是否生效、参数量到底多少。

为什么查：手动存档时统计到 1,664,622,720 参数，而锁定规格是 1,513,627,776，
差 151,028,736 ≈ 65,536 × 2,304，正好是一个词嵌入矩阵的大小 —— 像是 tie 没生效。
"""
import torch

P = "/root/autodl-tmp/ckpt_31b_v2/ckpt_stable_step200200.pt"
d = torch.load(P, map_location="cpu", mmap=True)
print("arch :", d.get("arch"))
print("vocab:", d.get("vocab"))
print("step :", d.get("step"), "· tokens_seen:", d.get("tokens_seen"))

m = d["model"]
print("\n键数 %d" % len(m))
for k in m:
    if any(t in k for t in ("emb", "head", "lm_head", "wte")):
        print("  %-24s %s" % (k, tuple(m[k].shape)))

a, b = m.get("tok_emb.weight"), m.get("lm_head.weight")
if a is None or b is None:
    cand = [k for k in m if "emb" in k]
    print("\n未找到标准键名，含 emb 的键：", cand)

if a is not None and b is not None:
    same_ptr = a.data_ptr() == b.data_ptr()
    same_sto = a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    print("\n两矩阵 data_ptr 相同 :", same_ptr)
    print("两矩阵 storage 相同  :", same_sto)
    print("   -> storage 相同 = 真正共享权重（tie 生效），只是 state_dict 存了两份")
    print("   -> storage 不同 = tie 未生效，实际参数多一个矩阵")

#: 参数统计：区分「tensor 总数」与「去重后（按 storage）的真实参数量」
seen, real, total = set(), 0, 0
for k, v in m.items():
    if not hasattr(v, "numel"):
        continue
    total += v.numel()
    sp = v.untyped_storage().data_ptr()
    if sp in seen:
        continue
    seen.add(sp)
    real += v.numel()
print("\ntensor 计数          : %d (%.4f B)" % (total, total / 1e9))
print("按 storage 去重后     : %d (%.4f B)" % (real, real / 1e9))
print("锁定规格             : 1,513,627,776 (1.5136 B)")
print("两者之差             : %d" % (real - 1513627776))
