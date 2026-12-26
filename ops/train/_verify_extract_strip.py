# -*- coding: utf-8 -*-
"""验证 --strip：键名干净、数值不变、能直接 load 进 GPT500。

前置：先用同一份 latest.pt 各抽一份 raw 和 strip（在 002 上跑）

    py D:\\_work\\rssh.py 002 --put ops/train/_extract_model.py <HOME>/_extract_model.py
    py D:\\_work\\rssh.py 002 --put ops/train/_verify_extract_strip.py <HOME>/_verify_strip.py
    # 抽两份（各 6 GB，跑完记得删）
    py D:\\_work\\rssh.py 002 "cd <HOME> && python _extract_model.py latest.pt archive/_probe_raw.pt"
    py D:\\_work\\rssh.py 002 "cd <HOME> && python _extract_model.py --strip latest.pt archive/_probe_strip.pt"
    py D:\\_work\\rssh.py 002 "cd <HOME>/repo && python <HOME>/_verify_strip.py"

全程 CPU：map_location="cpu"，不碰显卡，不影响正在跑的 DDP；约 6 GB 内存。
"""
import sys

import torch

sys.path.insert(0, "<HOME>/repo")

ARC = "<CKPT_DIR>/ckpt_31b_v2/archive/"
P_RAW, P_STRIP = ARC + "_probe_raw.pt", ARC + "_probe_strip.pt"

raw = torch.load(P_RAW, map_location="cpu", weights_only=False, mmap=True)
st = torch.load(P_STRIP, map_location="cpu", weights_only=False, mmap=True)

mr, ms = raw["model"], st["model"]
print("raw   keys[0] =", next(iter(mr)))
print("strip keys[0] =", next(iter(ms)))
print("raw   带前缀 =", any(k.startswith(("module.", "_orig_mod.")) for k in mr))
print("strip 带前缀 =", any(k.startswith(("module.", "_orig_mod.")) for k in ms))
print("两侧键数     =", len(mr), "/", len(ms))
print("wrappers_stripped =", st.get("wrappers_stripped"), "(期望 True)")
print("note =", st.get("note"))

#: 数值必须一个字节都没动
same = all(torch.equal(ms[k].float(), mr["module._orig_mod." + k].float()) for k in list(ms)[:40])
print("前 40 个张量数值一致 =", same)

print("\n=== 用真实 GPT500 严格加载（strict=True）===")
from research.pretrain500 import GPT500  # noqa: E402

arch = st["arch"]
print("arch =", arch, "vocab =", st["vocab"])
model = GPT500(vocab=st["vocab"], modern=True, tie=True, **arch)
res = model.load_state_dict(ms, strict=True)
print("load_state_dict(strict=True) 通过：missing =", len(res.missing_keys),
      "unexpected =", len(res.unexpected_keys))
print("参数总量 =", sum(p.numel() for p in model.parameters()))
